"""Complete stock allocations, independently verified with the ordinary native codec."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import gguf
from .resources import portable_relpath, atomic_write, canonical_json, digest, file_digest, file_digests, tensor_hashes, reject_alias, observe_phase

PREFIX='beellama.qk_sinq.'


def _metadata(reader):
    # Native quantize updates classification/provenance, not graph/tokenizer semantics.
    return {k: {'types':[int(t) for t in f.types], 'value':f.contents()}
            for k,f in reader.fields.items() if not k.startswith(('GGUF.','quantize.'))
            and k not in ('general.file_type','general.quantization_version')}


@observe_phase('baseline_tensor_inventory')
def _inspect(source, baseline, recipe, *, threads=1, readers=None):
    owned=readers is None
    if owned:readers=[]
    try:
        if owned:
            for path in (source,baseline):readers.append(gguf.GGUFReader(path))
        if len(readers)!=2:raise ValueError('baseline inspection requires source and stock readers')
        for r in readers:
            if r.endianess!=gguf.GGUFEndian.LITTLE or any(k.startswith(('split.',PREFIX)) for k in r.fields) or any(t.name.endswith('.sinq_scale2') for t in r.tensors):
                raise ValueError('baseline requires untransformed single-file GGUF')
            if r.fields['general.architecture'].contents()!='qwen35':
                raise ValueError('baseline requires Qwen35')
        original,stock=readers
        names={t.name for t in original.tensors}
        if len(names)!=len(original.tensors) or names!=set(recipe):
            raise ValueError('complete recipe must name every original tensor exactly once')
        if any(not isinstance(q,str) or q not in gguf.GGMLQuantizationType.__members__ for q in recipe.values()):
            raise ValueError('recipe requires exact uppercase GGUF qtypes')
        if any(t.tensor_type.name not in ('F32','F16','BF16') for t in original.tensors):
            raise ValueError('original source must contain only floating tensors')
        if _metadata(original)!=_metadata(stock):
            raise ValueError('source/baseline graph or tokenizer metadata mismatch')
        tensors={t.name:t for t in stock.tensors}
        if len(tensors)!=len(stock.tensors) or set(tensors)!=names:
            raise ValueError('source/baseline tensor names mismatch')
        hashes=tensor_hashes(((str(index)+':'+t.name,t.data) for index,r in enumerate(readers) for t in r.tensors),threads=threads)
        records={}
        for t in original.tensors:
            b=tensors[t.name]
            # Native GGML serialization can pad the original dimensions to rank four.
            if (t.shape.tolist()+[1]*(4-len(t.shape)))!=(b.shape.tolist()+[1]*(4-len(b.shape))) or b.tensor_type.name!=recipe[t.name]:
                raise ValueError('baseline shape or recipe allocation mismatch: '+t.name)
            records[t.name]={'shape':list(reversed(t.shape.tolist())), 'source_qtype':t.tensor_type.name,
                'qtype':b.tensor_type.name,'source_sha256':hashes['0:'+t.name],'stock_sha256':hashes['1:'+b.name]}
        return records,digest(_metadata(original))
    finally:
        if owned:
            for r in readers:r.data._mmap.close()


def _run(command, output, *, timeout, max_output_bytes, threads):
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),CUDA_VISIBLE_DEVICES='')
    # No pipes or unbounded log accumulation, even on a failing native command.
    with subprocess.Popen(command,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as process:
        start=time.monotonic()
        try:
            while process.poll() is None:
                if time.monotonic()-start>timeout:
                    raise TimeoutError('stock baseline native reencode timed out')
                if output.exists() and output.stat().st_size>max_output_bytes:
                    raise ValueError('stock baseline output budget exceeded')
                time.sleep(.02)
            if process.returncode:
                raise ValueError('ordinary native reencode failed (exit %d)'%process.returncode)
            if not output.is_file() or output.stat().st_size>max_output_bytes:
                raise ValueError('stock baseline output missing or budget exceeded')
        except BaseException:
            if process.poll() is None: process.kill()
            process.wait()
            raise


def lock_baseline(source, baseline, recipe, output, *, quantizer, native_validate,
                  imatrix=None, workspace_bytes=64<<20, max_output_bytes=1<<34,
                  threads=None, timeout=3600):
    """Reencode once, compare every payload, then publish an immutable v2 JSON lock."""
    source,baseline,output,quantizer=map(lambda p:Path(p).resolve(),(source,baseline,output,quantizer))
    imatrix=Path(imatrix).resolve() if imatrix is not None else None
    reject_alias(output,[source,baseline,quantizer]+([imatrix] if imatrix else []))
    if output.exists(): raise ValueError('baseline manifest already exists')
    if not callable(native_validate): raise ValueError('native loader validation is required')
    threads=(os.cpu_count() or 1) if threads is None else threads
    if (type(threads)!=int or not 1<=threads<=1024 or type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout<=0
            or type(workspace_bytes)!=int or workspace_bytes<1<<20 or type(max_output_bytes)!=int or max_output_bytes<=0):
        raise ValueError('invalid baseline resource bounds')
    if baseline.stat().st_size>max_output_bytes: raise ValueError('baseline output budget exceeded')
    recipe=dict(recipe)
    paths={'source':source,'baseline':baseline,'quantizer':quantizer}
    if imatrix: paths['imatrix']=imatrix
    hashes=file_digests(paths,threads=threads)
    records,metadata_sha256=_inspect(source,baseline,recipe,threads=threads)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stock-reencode-',dir=output.parent) as directory:
        directory=Path(directory); types=directory/'types.txt'; generated=directory/'verified.gguf'
        if any(any(c.isspace() for c in name) or '=' in name for name in recipe):
            raise ValueError('tensor name cannot be represented in native type file')
        types.write_text('\n'.join('^'+re.escape(n)+'$='+q.lower() for n,q in sorted(recipe.items())),encoding='utf-8')
        command=[str(quantizer),'--pure','--tensor-type-file',str(types),'--max-buffer-size',str(workspace_bytes//(1<<20))]
        if imatrix: command+=['--imatrix',str(imatrix)]
        # A quantized default activates native per-tensor patterns; the complete
        # allocation is checked below, so no unspecified fallback is accepted.
        command += [str(source),str(generated),'Q8_0',str(threads)]
        _run(command,generated,timeout=timeout,max_output_bytes=max_output_bytes,threads=threads)
        regenerated,metadata=_inspect(source,generated,recipe,threads=threads)
        if regenerated!=records or metadata!=metadata_sha256:
            raise ValueError('stock payload differs from independent ordinary native reencode')
        native_validate(baseline)
        if file_digests(paths,threads=threads)!=hashes:
            raise ValueError('baseline inputs changed during verification')
        manifest={'version':2,'kind':'sinq-stock-baseline','verification':'native-reencode-exact',
            'source_sha256':hashes['source'],'baseline_sha256':hashes['baseline'],
            'baseline_path':portable_relpath(baseline,output.parent),'recipe':recipe,'recipe_sha256':digest(recipe),
            'imatrix_sha256':hashes.get('imatrix'),'quantizer_sha256':hashes['quantizer'],
            'metadata_sha256':metadata_sha256,'tensors':records}
        manifest['checksum']=digest(manifest)
        atomic_write(output,canonical_json(manifest),max_bytes=64<<20)
        return manifest


@observe_phase('baseline_validation')
def load_baseline(manifest_path, source, *, threads=1, verified_inputs=None, baseline_override=None, readers=None):
    """Validate the entire closure, using bounded independent hash workers."""
    if isinstance(threads,bool) or not isinstance(threads,int) or not 1<=threads<=1024:
        raise ValueError('baseline threads must be an integer in 1..1024')
    manifest_path=Path(manifest_path).resolve(); source=Path(source).resolve()
    if manifest_path.stat().st_size>64<<20: raise ValueError('baseline manifest budget exceeded')
    def unique_object(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('duplicate baseline JSON field')
            result[key]=value
        return result
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'),object_pairs_hook=unique_object)
    keys={'version','kind','verification','source_sha256','baseline_sha256','baseline_path','recipe','recipe_sha256','imatrix_sha256','quantizer_sha256','metadata_sha256','tensors','checksum'}
    if not isinstance(manifest,dict) or set(manifest)!=keys:
        raise ValueError('invalid baseline manifest fields')
    body={k:v for k,v in manifest.items() if k!='checksum'}
    if digest(body)!=manifest['checksum'] or manifest['version']!=2 or manifest['kind']!='sinq-stock-baseline' or manifest['verification']!='native-reencode-exact':
        raise ValueError('invalid baseline manifest checksum/version/verification')
    for key in ('checksum','source_sha256','baseline_sha256','recipe_sha256','quantizer_sha256','metadata_sha256','imatrix_sha256'):
        value=manifest[key]
        if key=='imatrix_sha256' and value is None: continue
        if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
            raise ValueError('invalid baseline digest: '+key)
    stored=manifest['baseline_path']
    if not isinstance(stored,str):
        raise ValueError('invalid baseline path')
    baseline=(manifest_path.parent/stored).resolve()
    if Path(stored).anchor and (not Path(stored).is_absolute() or
                                stored!=portable_relpath(baseline,manifest_path.parent)):
        raise ValueError('baseline path must be relative to manifest or canonical across drives')
    if baseline_override is not None:
        if verified_inputs is None:raise ValueError('baseline snapshot override requires guarded verification')
        baseline=Path(baseline_override).resolve()
    paths={'source_sha256':source,'baseline_sha256':baseline}
    expected={key:manifest[key] for key in paths}
    fingerprints = (lambda: {key:verified_inputs.fingerprint(path) for key,path in paths.items()}) if verified_inputs is not None else (lambda:file_digests(paths,threads=threads))
    if fingerprints()!=expected:
        raise ValueError('baseline/source checkpoint digest mismatch')
    if digest(manifest['recipe'])!=manifest['recipe_sha256']:
        raise ValueError('baseline recipe digest mismatch')
    if readers is not None and verified_inputs is None:raise ValueError('borrowed baseline inventories require a guarded session')
    records,metadata=_inspect(source,baseline,manifest['recipe'],threads=threads,readers=readers)
    if records!=manifest['tensors'] or metadata!=manifest['metadata_sha256']:
        raise ValueError('baseline tensor or metadata closure mismatch')
    if fingerprints()!=expected:
        raise ValueError('baseline/source changed during readback')
    return manifest,baseline


def _stock_baseline_path(config,run):
    recorded=run.get('stock_baseline')
    path=config.get('stock_baseline_manifest')
    if recorded:
        recorded_path=(Path(config['candidate_manifest']).resolve().parent/recorded['manifest']).resolve()
        if file_digest(recorded_path)!=recorded['manifest_sha256']:
            raise ValueError('run stock baseline manifest checksum mismatch')
        if path is not None and Path(path).resolve()!=recorded_path:
            raise ValueError('configured stock baseline differs from candidate run')
        path=recorded_path
    return Path(path).resolve() if path is not None else None


def _stock_baseline(config,run,source,*,prepared=None):
    recorded=run.get('stock_baseline')
    path=_stock_baseline_path(config,run)
    if path is None:return None,None
    if prepared is not None:
        prepared.check(source,path)
        manifest=prepared.manifest
    else:
        manifest,baseline=load_baseline(path,source,threads=config['threads'])
    if manifest['recipe_sha256']!=run['recipe_sha256'] or manifest['imatrix_sha256']!=run['imatrix_sha256']:
        raise ValueError('candidate run recipe/imatrix differs from complete stock baseline')
    if recorded and (manifest['baseline_sha256']!=recorded['baseline_sha256'] or manifest['recipe_sha256']!=recorded['recipe_sha256']):
        raise ValueError('candidate run stock baseline model/recipe checksum mismatch')
    return Path(path).resolve(),manifest



def resolve_stock(config, directory, *, deadline_ns=None):
    """Resolve ordered native rules once, then replay the exact physical allocation."""
    from .native_codec import _validator
    from .kl import remaining_timeout
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory/'stock.json'
    source = Path(config['source'])
    limits = config['limits']
    threads = config['execution']['threads']
    allocation = config['allocation']
    suffix = '.exe' if os.name == 'nt' else ''
    quantizer = Path(config['bin_dir'])/('llama-quantize'+suffix)
    loader = Path(config['bin_dir'])/('llama-sinq-model'+suffix)
    timeout = limits['timeout_seconds']
    command = [str(quantizer), '--pure', '--max-buffer-size', str(limits['workspace_bytes']//(1<<20))]
    if 'types' in allocation:
        command += ['--tensor-type-file', allocation['types']]
    if 'imatrix' in config:
        command += ['--imatrix', config['imatrix']]
    inputs = [source, quantizer, loader]
    inputs.extend(Path(value) for value in (allocation.get('types'),config.get('imatrix'),config.get('stock')) if value)
    hashes = {path:file_digest(path) for path in inputs}
    if manifest.exists():
        raise FileExistsError('stock lock already exists')
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        generated = Path(temp)/'allocation.gguf'
        command += [str(source), str(generated), allocation.get('quant','Q8_0'), str(threads)]
        _run(command, generated, timeout=remaining_timeout(timeout,deadline_ns),
             max_output_bytes=min(limits['max_output_bytes'],limits['scratch_bytes']), threads=threads)
        reader = gguf.GGUFReader(generated)
        try:
            recipe = {t.name:t.tensor_type.name for t in reader.tensors}
        finally:
            reader.data._mmap.close()
        if 'stock' in config:
            stock = Path(config['stock'])
            if _inspect(source,stock,recipe,threads=threads) != _inspect(source,generated,recipe,threads=threads):
                raise ValueError('supplied stock differs from native allocation')
        else:
            stock = directory/'stock.gguf'
            if stock.exists():
                if file_digest(stock) != file_digest(generated):
                    raise ValueError('existing generated stock mismatch')
            else:
                os.link(generated,stock)

        def validate(path):
            _validator(loader,threads=threads,timeout=remaining_timeout(timeout,deadline_ns))(path)
            if any(file_digest(p)!=h for p,h in hashes.items()):
                raise ValueError('native allocation inputs changed')

        lock_baseline(source,stock,recipe,manifest,quantizer=quantizer,native_validate=validate,
                      imatrix=config.get('imatrix'),workspace_bytes=limits['workspace_bytes'],
                      max_output_bytes=limits['max_output_bytes'],threads=threads,
                      timeout=remaining_timeout(timeout,deadline_ns))
    return manifest
