"""Physical Qwen3.5 allocation and on-demand ordinary SINQ production."""
import math
from pathlib import Path
import re
import tempfile

import gguf
import numpy as np
from . import native_codec
from .schemas import NATIVE_QTYPES, parameters
from .resources import digest, file_digest
from .kl import remaining_timeout
from .baseline import load_baseline

NUMERICS='fp16-source-statistics;fp32-best-preupdate;serialized-f16-diagonal;original-W/t;imatrix*t^2'
ROOT=Path(__file__).resolve().parents[3]


def source_identity():
    paths=[ROOT/'src/llama-sinq.cpp',ROOT/'tools/sinq/native-codec.cpp',ROOT/'ggml/src/ggml.c',ROOT/'ggml/src/ggml-quants.c']
    paths+=sorted((ROOT/'src/sinq').glob('*'))
    return digest({p.relative_to(ROOT).as_posix():file_digest(p) for p in paths if p.is_file()})


def _fingerprint(path,verified_inputs=None):
    return verified_inputs.fingerprint(path) if verified_inputs is not None else file_digest(path)


def _runtime_fingerprint(binary,verified_inputs=None):
    from .implementation import native_runtime_fingerprint
    if verified_inputs is None:return native_runtime_fingerprint({'bridge':binary})
    executable=Path(binary).resolve()
    files={'executable':verified_inputs.fingerprint(executable)}
    for label,directory in [('bin',executable.parent),('lib',executable.parent.parent/'lib'),('lib64',executable.parent.parent/'lib64')]:
        if not directory.is_dir():continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or not (path.suffix.lower() in ('.dll','.so','.dylib') or '.so.' in path.name):continue
            if label!='bin' and not path.name.startswith(('ggml','llama','libggml','libllama')):continue
            if not path.resolve().is_relative_to(executable.parent.parent):raise ValueError('native dependency escapes configured prefix')
            files[label+'/'+path.name]=verified_inputs.fingerprint(path)
    return {'bridge':files}


ROLES = frozenset("attn_q attn_k attn_v attn_qkv attn_gate attn_output ssm_beta ssm_alpha ssm_out ffn_gate ffn_up ffn_down".split())
BLOCK = re.compile(r"blk\.([0-9]+)\.([a-z0-9_]+)\.weight")


def classify_blocks(metadata, names):
    count = metadata.get('qwen35.block_count')
    mtp = metadata.get('qwen35.nextn_predict_layers',0)
    if type(count) is not int or type(mtp) is not int or not 0 <= mtp < count <= 512:
        raise ValueError('invalid Qwen3.5 layer bounds')
    main = count-mtp
    if 'qwen35.attention.recurrent_layers' in metadata:
        flags = metadata['qwen35.attention.recurrent_layers']
        if not isinstance(flags,list):
            flags = [flags]*count
        if (len(flags)!=count or any(type(x) not in (int,bool) or x not in (0,1) for x in flags)
                or any(flags[main:])):
            raise ValueError('invalid recurrent flags or recurrent MTP')
    else:
        interval = metadata.get('qwen35.full_attention_interval',4)
        if type(interval) is not int or not 0 < interval < 2**32:
            raise ValueError('invalid full attention interval')
        flags = [(i+1)%interval != 0 for i in range(main)]
    roles = [set() for _ in range(main)]
    for name in names:
        match = BLOCK.fullmatch(name)
        if match:
            layer = int(match[1])
            if layer >= count:
                raise ValueError('tensor outside model blocks')
            if layer < main:
                roles[layer].add(match[2])
    kinds = []
    qkv = {'attn_q','attn_k','attn_v'}
    norms = {'attn_q_norm','attn_k_norm'}
    for i, found in enumerate(roles):
        if flags[i]:
            split = {'attn_qkv','attn_gate'} <= found and 'attn_qkv_gate' not in found
            fused = 'attn_qkv_gate' in found and not found & {'attn_qkv','attn_gate'}
            valid = (split or fused) and {'ssm_conv1d','ssm_out'} <= found and not found & (qkv|norms|{'attn_output'})
            kinds.append('recurrent_ssm')
        else:
            split = qkv <= found and 'attn_qkv' not in found
            fused = {'attn_qkv'}|norms <= found and not found & qkv
            valid = (split or fused) and 'attn_output' in found and not found & {
                'ssm_conv1d','ssm_out','attn_gate','attn_qkv_gate'}
            kinds.append('full_attention')
        if not valid:
            raise ValueError(f'ambiguous or conflicting topology in block {i}')
    return kinds


def resolve_allocation(reader, baseline, limits):
    fields = {k:v.contents() for k,v in reader.fields.items() if k in (
        'qwen35.block_count','qwen35.nextn_predict_layers','qwen35.attention.recurrent_layers',
        'qwen35.full_attention_interval')}
    kinds = classify_blocks(fields, (t.name for t in reader.tensors))
    result = {}
    for tensor in sorted(reader.tensors,key=lambda t:t.name):
        name = tensor.name
        record = baseline['tensors'][name]
        # Baseline inventory already converted GGUF [columns, rows] to cache order.
        shape, qt = record['shape'], record['qtype']
        block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[qt]]
        match = BLOCK.fullmatch(name)
        layer, role = (int(match[1]),match[2]) if match else (None,None)
        kind = kinds[layer] if layer is not None and layer < len(kinds) else None
        if shape[-1] % block:
            raise ValueError('unaligned physical codec: '+name)
        mutable = (kind is not None and role in ROLES and qt in NATIVE_QTYPES-{'IQ1_S','IQ1_M'}
                   and len(shape)==2 and shape[0]>=2 and shape[1]%4==0
                   and record['source_qtype'] in ('F32','F16','BF16'))
        if mutable:
            if qt in ('IQ2_XXS','IQ2_XS') and not baseline['imatrix_sha256']:
                raise ValueError('codec requires frozen imatrix')
            if tensor.n_bytes+math.prod(shape)*4 >= limits['workspace_bytes']//2 or limits['workspace_bytes']>1<<30:
                raise ValueError('source tensor exceeds native resident workspace')
        bits = re.match(r'I?Q([0-9]+)',qt)
        result[name] = dict(record,name=name,layer=layer,role=role,block_kind=kind,
                            nominal_bits=int(bits[1]) if bits else 8*size/block,
                            packed_bytes=math.prod(shape)//block*size,actual_bpw=8*size/block,
                            mutable=mutable)
    return result


def _importance(path,name,k,*,reader=None,tensors=None):
    if path is None:return None
    owned=reader is None
    if owned:reader=gguf.GGUFReader(path)
    try:
        if tensors is None:tensors={t.name:t for t in reader.tensors}
        if name+'.in_sum2' not in tensors or name+'.counts' not in tensors:raise ValueError('imatrix lacks selected tensor: '+name)
        sums=tensors[name+'.in_sum2'];counts=tensors[name+'.counts']
        if sums.tensor_type!=gguf.GGMLQuantizationType.F32 or counts.tensor_type!=gguf.GGMLQuantizationType.F32:raise ValueError('imatrix requires floating sums/counts')
        a=np.asarray(sums.data,dtype=np.float32).reshape(-1);c=np.asarray(counts.data,dtype=np.float32).reshape(-1)
        if a.size!=k or c.size!=1 or not np.isfinite(a).all() or not np.isfinite(c).all() or c[0]<=0 or (a<0).any():raise ValueError('invalid imatrix statistics')
        values=(a/c[0]).astype('<f4')
        if not np.isfinite(values).all():raise ValueError('imatrix importance overflow')
        return values
    finally:
        if owned:reader.data._mmap.close()


def preflight(config, *, verified_inputs=None):
    source = Path(config['source'])
    baseline, stock = load_baseline(config['stock_baseline_manifest'],source,
                                    threads=config['execution']['threads'],verified_inputs=verified_inputs)
    imatrix = _fingerprint(config['imatrix'],verified_inputs) if 'imatrix' in config else None
    if imatrix != baseline['imatrix_sha256']:
        raise ValueError('imatrix differs from stock baseline')
    reader = gguf.GGUFReader(source)
    try:
        inventory = resolve_allocation(reader,baseline,config['limits'])
    finally:
        reader.data._mmap.close()
    if not any(v['mutable'] for v in inventory.values()):
        raise ValueError('no eligible conditioned allocation')
    return inventory, baseline, stock


def provenance(common, spec):
    if spec is None:
        return dict(common,sinq=None,generator={'generator':'stock'})
    normalization = {k:spec[k] for k in ('strip_width','iterations','strength')}
    return dict(common,generator=spec,sinq=dict(normalization,algorithm='sinkhorn_log',numerics=NUMERICS))


def encode_batch(config, store, tensor, importance, detail, common, specs):
    limits = config['limits']
    n,k = detail['shape']
    stock = specs == [None]
    required = tensor.n_bytes + (4*k if importance is not None else 0) + len(specs)*(detail['packed_bytes']+2*k)
    if required > limits['scratch_bytes'] or len(specs)>1024:
        raise ValueError('native batch exceeds scratch or count budget')
    with tempfile.TemporaryDirectory(prefix='sinq-batch-') as temp:
        directory = Path(temp)
        weights = directory/'source.bin'
        native_codec.copy_tensor_bytes(tensor,weights,max_bytes=limits['workspace_bytes'])
        if file_digest(weights)!=common['input_sha256']:
            raise ValueError('source matrix digest changed')
        output = directory/'encoded'
        request = dict(schema_version=2,operation='stock' if stock else 'generate',weights=str(weights),
                       output=str(output),source_type=detail['source_qtype'].lower(),rows=n,columns=k,
                       codec=detail['qtype'].lower(),threads=config['execution']['threads'],
                       workspace_bytes=limits['workspace_bytes'],max_output_bytes=limits['max_output_bytes'])
        if importance is not None:
            importance.tofile(directory/'imatrix.f32')
            request['importance'] = str(directory/'imatrix.f32')
        if not stock:
            request.update(candidates=specs,max_candidates=len(specs))
        response = native_codec.request(config['native_bridge'],request,directory,
            timeout=remaining_timeout(limits['timeout_seconds'],config.get('deadline_ns')))
        if (response.get('codec','').lower()!=request['codec'] or response.get('requested_threads')!=request['threads']
                or any(response.get(key)!=request[key] for key in ('schema_version','operation','rows','columns'))):
            raise ValueError('native response does not match request')
        if stock:
            payload = output/'stock.bin'
            if response.get('payload')!='stock.bin' or 'scales' in response or file_digest(payload)!=detail['stock_sha256']:
                raise ValueError('native stock candidate differs from locked allocation')
            return [store.put_files(provenance(common,None),payload)]
        records = response['candidates']
        if len(records)!=len(specs) or response['encode_count']!=len(specs):
            raise ValueError('incomplete native candidate batch')
        for i,(item,spec) in enumerate(zip(records,specs)):
            if (item['encoded'] is not True or type(item['index']) is not int or item['index']!=i
                    or parameters(item['parameters'])!=spec or
                    item['payload']!=f'candidate-{i}.bin' or item['scales']!=f'candidate-{i}.f16'):
                raise ValueError('native candidate order or parameters mismatch')
        return [store.put_files(provenance(common,spec),output/item['payload'],output/item['scales'])
                for item,spec in zip(records,specs)]


def generate(config, proposals, *, resume=None, verified_inputs=None):
    """Materialize only admitted complete maps. None selects the stock tensor."""
    from .generation_state import run_generation
    return run_generation(config,resume,proposals,verified_inputs)
