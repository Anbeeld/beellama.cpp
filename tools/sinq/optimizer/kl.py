"""Aligned full-vocabulary KL(p_reference || p_candidate), including native ppl-full."""
import sys
import csv
import math
import os
import re
import time
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
import gguf
from .resources import (HELD_OUT_NAME, LARGE_REFERENCE_BYTES, check_deadline, atomic_write,
                        canonical_json, digest, file_digest, reject_alias, record_cache, observe_phase)
from .schemas import read_json


def validate_split(split):
    if split not in ('selection','research-selection'):
        raise ValueError('optimization requires a designated research selection split, never final-test')


def full_vocabulary_kl(reference_logits,candidate_logits,reference_targets,candidate_targets):
    p=np.asarray(reference_logits,dtype=np.float64); q=np.asarray(candidate_logits,dtype=np.float64)
    if p.ndim!=2 or p.shape!=q.shape or min(p.shape)<1 or len(reference_targets)!=p.shape[0] or not np.array_equal(reference_targets,candidate_targets):
        raise ValueError('logit vocabulary/target alignment mismatch')
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        raise ValueError('nonfinite logits')
    def logsoftmax(x):
        x=x-x.max(axis=1,keepdims=True)
        return x-np.log(np.exp(x).sum(axis=1,keepdims=True))
    lp,lq=logsoftmax(p),logsoftmax(q)
    rows=[math.fsum((np.exp(a)*(a-b)).tolist()) for a,b in zip(lp,lq)]
    value=math.fsum(rows)/len(rows)
    if value < -1e-12: raise ValueError('negative KL beyond rounding tolerance')
    return max(0.0,value)


def _model_identity(path, reference=False, *, reader=None):
    owned=reader is None
    r=gguf.GGUFReader(path) if owned else reader
    try:
        if reference and any(t.tensor_type not in (gguf.GGMLQuantizationType.BF16,gguf.GGMLQuantizationType.F32) for t in r.tensors):
            raise ValueError('reference must contain BF16/F32 original weights, not quantized/F16 weights')
        architecture=r.fields['general.architecture'].contents()
        return digest({k:v.contents() for k,v in r.fields.items()
            if k.startswith('tokenizer.') or k.startswith(architecture+'.') or k=='general.architecture'})
    finally:
        if owned:r.data._mmap.close()


def reference_bytes(count, vocab):
    return 24 + count*4 + (count-1)*(8 + 4*((vocab+1)//2))


def _header(path, max_tokens):
    if sys.byteorder != 'little':raise ValueError('unsupported reference endianness')
    with open(path,'rb') as f:
        data=f.read(24)
        if len(data)!=24: raise ValueError('truncated native logits header')
        magic,ctx,vocab,count=struct.unpack('<8sIIQ',data)
        if magic!=b'_logitF1' or not ctx or not vocab or count<2 or count>max_tokens:
            raise ValueError('invalid native full-corpus logits header/budget')
        expected=reference_bytes(count,vocab)
        if Path(path).stat().st_size!=expected: raise ValueError('native reference size mismatch')
        tokens=np.frombuffer(f.read(count*4),dtype='<i4').tolist()
        if len(tokens)!=count or any(t<0 or t>=vocab for t in tokens): raise ValueError('invalid reference token IDs')
        return {'context':ctx,'vocabulary':vocab,'tokens':tokens}



SCREENING_VERSION = 1
ROW_FIELDS = ('input_index','context_position','target_token','kld','base_nll',
              'candidate_nll','top1_agree','candidate_top1')


def _limit(n):
    if type(n) is not int or n == 1 or not 0 <= n < 2**31:
        raise ValueError('invalid full-context prediction limit')
    return n


def prediction_indices(header, ctx_limit=0):
    count, context = len(header['tokens']) - 1, header['context']
    width = min(_limit(ctx_limit) or context, context)
    for start in range(0, count, context):
        yield from range(start, min(start + width, count))


def score_rows(path, header, ctx_limit=0):
    values, contexts = [], []
    context, vocab = header['context'], header['vocabulary']
    with Path(path).open(newline='', encoding='ascii') as stream:
        rows = csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
        if next(rows, None) != list(ROW_FIELDS):
            raise ValueError('invalid native KL header')
        for i in prediction_indices(header, ctx_limit):
            if i % 4096 == 0:
                check_deadline()
            row = next(rows, None)
            if row is None or len(row) != len(ROW_FIELDS):
                raise ValueError('native KL row count or column count mismatch')
            if row[:3] != list(map(str, (i, i % context, header['tokens'][i+1]))):
                raise ValueError('native KL output token alignment mismatch')
            kld, base, candidate = map(float, row[3:6])
            if (not all(map(math.isfinite, (kld, base, candidate))) or kld < -1e-7
                    or row[6] not in ('0','1') or not row[7].isdigit() or int(row[7]) >= vocab):
                raise ValueError('invalid native token KL metrics')
            if i % context == 0:
                contexts.append([])
            contexts[-1].append(kld)
            values.append(kld)
        if not values or next(rows, None) is not None:
            raise ValueError('native KL target count mismatch')
    return dict(score=max(0.,math.fsum(values)/len(values)), scored_predictions=len(values),
                ctx_limit=ctx_limit, screened=0 < ctx_limit < context,
                contexts=[dict(count=len(c), kld_sum=math.fsum(c)) for c in contexts],
                logical_consumed_bytes=24+4*len(header['tokens'])+len(values)*(8+4*((vocab+1)//2)),
                rows_sha256=file_digest(path))


def evaluation_id(state_id, manifest, corpus_sha256, policy, implementation, ctx_limit):
    return digest(dict(state_id=state_id, reference_manifest=digest(manifest), corpus=corpus_sha256,
                       policy=policy, implementation=implementation, screening_version=SCREENING_VERSION,
                       ctx_limit=_limit(ctx_limit)))


def remaining_timeout(timeout, deadline_ns):
    if deadline_ns is None:
        return timeout
    remaining = deadline_ns - time.monotonic_ns()
    if remaining <= 0:
        raise TimeoutError('selection deadline expired')
    return min(timeout, remaining / 10**9)


def resolve_cuda_devices(devices, *, deadline_ns=None, timeout=15):
    from .schemas import validate_device
    query = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,pci.bus_id,driver_version',
                            '--format=csv,noheader'], capture_output=True, check=True,
                           timeout=remaining_timeout(min(timeout,15),deadline_ns))
    inventory = {}
    for row in csv.reader(query.stdout.decode('utf-8').splitlines(), skipinitialspace=True):
        if len(row) != 5:
            raise RuntimeError('invalid CUDA inventory')
        index, uuid, name, pci, driver = row
        validate_device(uuid)
        if (not index.isdigit() or not name or not driver or not re.fullmatch(
                r'(?:0000)?[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]', pci)):
            raise RuntimeError('invalid CUDA GPU identity')
        if int(index) in inventory or uuid.lower() in inventory:
            raise RuntimeError('ambiguous CUDA devices')
        gpu = dict(index=int(index),uuid=uuid,name=name,pci_bus_id=pci.lower()[-12:],driver=driver)
        inventory[int(index)] = inventory[uuid.lower()] = gpu
    result = []
    for device in devices:
        validate_device(device)
        gpu = inventory.get(device.lower() if isinstance(device,str) else device)
        if not gpu or gpu in result:
            raise RuntimeError('requested CUDA GPU unavailable or duplicate')
        result.append(gpu)
    if not result:
        raise ValueError('CUDA requires a device')
    return result


def verify_reference_policy(reference_policy, policy, *, prepared=False, reference_policy_sha256=None):
    if reference_policy_sha256 is not None and reference_policy_sha256 != digest(reference_policy):
        raise ValueError('native KL reference policy hash mismatch')
    if not isinstance(reference_policy,dict):
        raise ValueError('missing reference policy')
    if reference_policy == policy:
        return
    if not prepared or not reference_policy_sha256:
        raise ValueError('native KL reference policy identity mismatch')
    original, actual = dict(reference_policy), dict(policy)
    original_gpu, actual_gpu = original.pop('gpu',None), actual.pop('gpu',None)
    for p in (original, actual):
        if p.get('device') != 'cuda' or p.get('execution',{}).get('backend') != 'cuda':
            raise ValueError('prepared device exception requires CUDA')
        p['execution'] = dict(p['execution'])
        p['execution'].pop('cuda_device',None)
    if (original != actual or not original_gpu or not actual_gpu or
            any(not original_gpu.get(k) or original_gpu[k] != actual_gpu.get(k) for k in ('name','driver'))):
        raise ValueError('prepared cross-device reference changes numerical/runtime policy')


class _SelectionReference:
    """One fresh content check per session, bound to the exact v2 manifest."""
    def __init__(self, path, manifest, stack):
        from .trusted_reference import GuardedFile
        self.path = Path(path).resolve()
        self.guard = stack.enter_context(GuardedFile(self.path)) if os.name=='nt' and stack is not None else None
        self.identity = self._identity()
        self.manifest_sha256 = digest(manifest)
        self.sha256 = file_digest(self.path,allow_large_selection_reference=True)
        if self.sha256 != manifest['reference_sha256']:
            raise ValueError('native KL reference identity mismatch')

    def _identity(self):
        stat = self.path.stat()
        return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns

    def check(self, path, manifest):
        if self.guard:
            self.guard.check()
        if (Path(path).resolve()!=self.path or self._identity()!=self.identity
                or digest(manifest)!=self.manifest_sha256
                or _header(self.path,len(manifest['alignment']['tokens']))!=manifest['alignment']):
            raise ValueError('authenticated selection reference changed')
        return self.sha256


class NativeKLEvaluator:
    """Explicit CPU/CUDA native full-corpus wrapper; timeout is a hard budget.

    Native _logitF1 stores the established compressed full-vocabulary reference
    log-probabilities, NOT target-only NLL. The binary digest binds that encoding.
    """
    def __init__(self, executable, *, context=32, batch=24, microbatch=24, max_tokens=32, timeout=120, threads=None, execution=None, deadline_ns=None, resolved_gpu=None):
        self.deadline_ns=deadline_ns
        self.executable=Path(executable).resolve()
        threads=(os.cpu_count() or 1) if threads is None else threads
        if type(threads) is not int or not 1<=threads<=1024:
            raise ValueError('threads must be an integer in 1..1024')
        if any(type(v) is not int or v<=0 for v in (context,batch,microbatch,max_tokens)) or type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout<=0 or microbatch>batch:
            raise ValueError('invalid native evaluator budgets')
        self.context=context; self.batch=batch; self.microbatch=microbatch
        self.max_tokens=max_tokens; self.timeout=timeout; self.threads=threads
        from .schemas import native_kl_execution
        from .implementation import native_runtime_fingerprint
        self.execution=native_kl_execution({} if execution is None else execution)
        self.gpu=None; self.last_execution=None
        self.runtime=native_runtime_fingerprint({'evaluator':self.executable})
        if self.execution['backend']=='cuda':
            try:
                device=self.execution['cuda_device']
                self.gpu=resolved_gpu or resolve_cuda_devices([device],deadline_ns=deadline_ns,timeout=timeout)[0]
                if device!=self.gpu['index'] and str(device).lower()!=self.gpu['uuid'].lower():
                    raise ValueError('resolved CUDA device mismatch')
                probe=subprocess.run([str(self.executable),'--list-devices'],env=self._environment(),capture_output=True,timeout=remaining_timeout(min(30,timeout),deadline_ns),check=True)
                text=probe.stdout+probe.stderr
                if not text:
                    # Some Windows builds exit before buffered list output is flushed.
                    probe=subprocess.run([str(self.executable),'--verbose','--list-devices'],
                        env=self._environment(),capture_output=True,
                        timeout=remaining_timeout(min(30,timeout),deadline_ns),check=True)
                    text=probe.stdout+probe.stderr
                devices=re.findall(rb'CUDA[0-9]+:',text)
                if devices!=[b'CUDA0:'] and (devices or b'found 1 CUDA devices' not in text
                        or re.findall(rb'Device (\d+):',text)!=[b'0']):
                    raise RuntimeError('native executable has no CUDA support/device')
            except (TimeoutError,subprocess.TimeoutExpired):
                raise
            except (OSError,subprocess.SubprocessError) as error:
                raise RuntimeError('CUDA discovery/support unavailable') from error
        self.policy={'context':context,'batch':batch,'microbatch':microbatch,'threads':threads,'device':self.execution['backend'],'execution':self.execution,'gpu':self.gpu,'warmup':False,'fit':False,'split_mode':'none','op_offload':bool(self.gpu),'runtime':self.runtime,'reset':'every-context-no-overlap','format':'_logitF1','binary_sha256':file_digest(self.executable)}

    selection_reference = None

    def reference_digest(self, path, manifest):
        if self.selection_reference is not None:
            return self.selection_reference.check(path,manifest)
        return file_digest(path)

    def _environment(self):
        # Numerical environment overrides must not leak in from the launching shell.
        env={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_ARG_','GGML_','CUDA_','CUBLAS_','NVIDIA_TF32_'))}
        env.update(OMP_NUM_THREADS=str(self.threads),MKL_NUM_THREADS=str(self.threads),
            CUDA_VISIBLE_DEVICES=self.gpu['uuid'] if self.gpu else '')
        if self.gpu:
            env.update(GGML_CUDA_CUBLAS_COMPUTE_TYPE=self.execution['cublas_compute_type'],
                GGML_CUDA_MMQ_PREC=self.execution['mmq_precision'])
        return env

    def _check_runtime(self):
        from .implementation import native_runtime_fingerprint
        if native_runtime_fingerprint({'evaluator':self.executable})!=self.runtime:
            raise ValueError('native executable/runtime changed during evaluation')

    def _run(self,model,corpus,reference,token_output,generate=False,*,ctx_limit=0):
        if _limit(ctx_limit) and generate:raise ValueError('cannot generate partial reference')
        self._check_runtime()
        args=[str(self.executable),'-m',str(Path(model).resolve()),'-f',str(Path(corpus).resolve()),'--ppl-full','-c',str(self.context),'-b',str(self.batch),'-ub',str(self.microbatch),'-t',str(self.threads),'-tb',str(self.threads),'-ngl','999' if self.gpu else '0','--cache-type-k',self.execution['cache_type_k'],'--cache-type-v',self.execution['cache_type_v'],'--flash-attn',self.execution['flash_attention'],'--kld-token-output',str(token_output), '--save-all-logits' if generate else '--kl-divergence-base',str(reference)]
        args.extend(['--no-warmup','--split-mode','none','--fit','off','--verbose'])
        if self.gpu:args.extend(['--device','CUDA0'])
        else:args.extend(['--device','none','--no-op-offload'])
        if not generate:
            args.append('--kl-divergence')
            if ctx_limit:args.extend(['--ppl-full-ctx-limit',str(ctx_limit)])
        started=time.perf_counter()
        with observe_phase('native_kl_process'):
            result=subprocess.run(args,env=self._environment(),capture_output=True,timeout=remaining_timeout(self.timeout,self.deadline_ns),check=False)
        if result.returncode:
            # Avoid copying arbitrary model/corpus data from tool logs to artifacts.
            raise RuntimeError(f'native KL process failed with exit code {result.returncode} (backend={self.execution["backend"]}; check GPU capacity/support)')
        log=(getattr(result,'stdout',b'') or b'')+(getattr(result,'stderr',b'') or b'')
        text=log.decode('utf-8',errors='replace')
        offload=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',text)
        actual=tuple(map(int,offload[-1])) if offload else (0,0)
        if not self.gpu and (actual[0] or re.search(r'(using device CUDA|CUDA\d+ compute buffer size)',text)):
            raise RuntimeError('CPU execution unexpectedly used CUDA')
        if self.gpu:
            devices=re.findall(r'using device (CUDA\d+) \([^\n]+?\) \(([0-9a-fA-F:.]+)\)',text)
            if actual[0]<=0 or actual[0]!=actual[1] or devices!=[('CUDA0',self.gpu['pci_bus_id'])]:
                raise RuntimeError('CUDA full offload/physical GPU evidence missing or mismatched; CPU fallback rejected')
        self.last_execution=dict(command=args,wall_seconds=time.perf_counter()-started,
            offloaded_layers=actual[0],total_layers=actual[1],gpu=self.gpu,
            native_log_sha256=__import__('hashlib').sha256(log).hexdigest(),
            timings=[line for line in text.splitlines() if re.search(r'(load time|eval time|total time|ppl-full timing:).*',line)])
        self._check_runtime()

    def create_reference(self,model,corpus,output,*,expected_tokens=None):
        output=Path(output); model=Path(model); corpus=Path(corpus)
        if output.name.casefold()==HELD_OUT_NAME:
            raise ValueError('held-out reference requires TrustedLargeReference')
        reject_alias(output,[model,corpus,self.executable])
        if output.exists() or output.with_suffix(output.suffix+'.json').exists(): raise ValueError('reference output exists')
        if expected_tokens is not None and not 2<=len(expected_tokens)<=self.max_tokens: raise ValueError('token budget exceeded')
        if corpus.stat().st_size>self.max_tokens*1024:
            raise ValueError('corpus byte budget exceeded')
        tokenizer=_model_identity(model,reference=True)
        output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            ref=Path(tmp)/'reference.bin'; rows=Path(tmp)/'tokens.tsv'
            self._run(model,corpus,ref,rows,generate=True)
            header=_header(ref,self.max_tokens)
            if (expected_tokens is not None and header['tokens']!=list(expected_tokens)) or header['context']!=self.context:
                raise ValueError('reference tokenization/context mismatch')
            manifest={'schema_version':2,'execution_evidence':self.last_execution,'source_sha256':file_digest(model),'corpus_sha256':file_digest(corpus),'reference_sha256':file_digest(ref,allow_large_selection_reference=True),'tokenizer':tokenizer,'policy':self.policy,'alignment':header}
            os.link(ref,output)
            atomic_write(output.with_suffix(output.suffix+'.json'),canonical_json(manifest),max_bytes=64 << 20)
        return manifest

    @observe_phase('canonical_native_kl_evaluation')
    def evaluate(self,model,corpus,reference,*,split='selection',cache_directory=None,ctx_limit=0,
                 state_id=None,implementation=None,manifest_path=None,source=None,force=False,token_output=None):
        _limit(ctx_limit)
        remaining_timeout(self.timeout,self.deadline_ns)
        self.last_execution=None
        validate_split(split)
        reference=Path(reference)
        if (reference.name.casefold()==HELD_OUT_NAME or
                (reference.stat().st_size>=LARGE_REFERENCE_BYTES and
                 (self.selection_reference is None or reference.resolve()!=self.selection_reference.path))):
            raise ValueError('large held-out reference requires TrustedLargeReference and the final-evaluation runner; no automatic reference hash')
        self._check_runtime()
        sidecar=Path(manifest_path) if manifest_path else reference.with_suffix(reference.suffix+'.json')
        if sidecar.stat().st_size>64 << 20 or Path(corpus).stat().st_size>self.max_tokens*1024:
            raise ValueError('reference manifest/corpus byte budget exceeded')
        manifest=read_json(sidecar,max_bytes=64<<20)
        header=_header(reference,self.max_tokens)
        if source is not None and (manifest['source_sha256']!=file_digest(source) or _model_identity(source,True)!=manifest['tokenizer']):
            raise ValueError('native KL reference source mismatch')
        if (header['context']!=self.context or manifest.get('schema_version')!=2 or manifest['policy']!=self.policy
                or manifest['reference_sha256']!=self.reference_digest(reference,manifest)
                or manifest['corpus_sha256']!=file_digest(corpus) or manifest['alignment']!=header
                or _model_identity(model)!=manifest['tokenizer']):
            raise ValueError('native KL reference/model/corpus/policy mismatch')
        expected_offload=manifest.get('execution_evidence',{})
        if self.gpu and (expected_offload.get('gpu')!=self.gpu or
                         any(type(expected_offload.get(k)) is not int or expected_offload[k]<=0
                             for k in ('offloaded_layers','total_layers')) or
                         expected_offload['offloaded_layers']!=expected_offload['total_layers']):
            raise ValueError('CUDA reference execution evidence mismatch')
        if implementation is None:
            from .implementation import implementation_fingerprint
            implementation=implementation_fingerprint()['checksum']
        model_hash=file_digest(model)
        key=evaluation_id(state_id or model_hash,manifest,manifest['corpus_sha256'],self.policy,implementation,ctx_limit)
        identity=dict(evaluation_id=key,model_sha256=model_hash,split=split)
        cached=Path(cache_directory)/f'{key}.json' if cache_directory and not force and token_output is None else None
        if cached and cached.exists():
            record=read_json(cached)
            if record.get('identity')!=identity or record.get('checksum')!=digest({k:v for k,v in record.items() if k!='checksum'}): raise ValueError('KL cache identity/checksum mismatch')
            score=record['score']
            if type(score) not in (int,float) or not math.isfinite(score) or score<0:
                raise ValueError('invalid cached KL score')
            self.last_execution=record['execution_evidence']
            record_cache('model_kl',True)
            return score
        record_cache('model_kl',False)
        with tempfile.TemporaryDirectory() as tmp:
            rows=Path(token_output) if token_output else Path(tmp)/f'{key}.tsv'
            if rows.exists() or rows.is_symlink():raise FileExistsError('token output exists')
            self._run(model,corpus,reference,rows,ctx_limit=ctx_limit)
            if self.reference_digest(reference,manifest)!=manifest['reference_sha256']:
                raise ValueError('native evaluator mutated the locked reference')
            if self.gpu and self.last_execution['total_layers']!=expected_offload['total_layers']:
                raise ValueError('CUDA actual offload layout differs from reference')
            metrics=score_rows(rows,header,ctx_limit)
            if file_digest(model)!=model_hash or file_digest(corpus)!=manifest['corpus_sha256'] or read_json(sidecar,max_bytes=64<<20)!=manifest:
                raise ValueError('native KL inputs changed during evaluation')
            self.last_execution.update(metrics,evaluation_id=key,reference_bytes=reference.stat().st_size)
            score=metrics['score']
        if cached:
            record={'identity':identity,'score':score,'execution_evidence':self.last_execution}; record['checksum']=digest(record)
            atomic_write(cached,canonical_json(record),max_bytes=1 << 20)
        return score


def _kl_evaluator(config, *, max_tokens, reference=None, prepared_gpu=None,
                  reference_policy_sha256=None, deadline_ns=None, resolved_devices=None,
                  selection_reference=None, stack=None):
    """Create the selection oracle or qualify one prepared peer against its origin."""
    execution = dict(config['execution'])
    numerical = {k:execution.pop(k) for k in ('threads','context','batch','microbatch')}
    devices = execution.pop('devices')
    timeout = config['limits']['timeout_seconds']
    gpu = None
    if execution['backend']=='cuda':
        resolved = resolved_devices or resolve_cuda_devices(devices,deadline_ns=deadline_ns,timeout=timeout)
        index = 0 if prepared_gpu is None else prepared_gpu
        if type(index) is not int or not 0<=index<len(devices) or len(resolved)!=len(devices):
            raise ValueError('invalid prepared GPU ordinal')
        gpu = resolved[index]
        execution['cuda_device'] = devices[index]
    elif prepared_gpu is not None:
        raise ValueError('prepared peer requires CUDA')
    executable = Path(config['bin_dir'])/('llama-perplexity.exe' if os.name=='nt' else 'llama-perplexity')
    evaluator = NativeKLEvaluator(executable,**numerical,max_tokens=max_tokens,timeout=timeout,
                                  execution=execution,deadline_ns=deadline_ns,resolved_gpu=gpu)
    reference = reference or config.get('reference')
    if reference:
        if Path(reference['file']).name.casefold()==HELD_OUT_NAME:
            raise ValueError('held-out reference requires TrustedLargeReference')
        manifest = read_json(reference['manifest'],max_bytes=64<<20)
        header = _header(reference['file'],max_tokens)
        if (manifest.get('schema_version')!=2 or manifest['source_sha256']!=file_digest(config['source'])
                or manifest['tokenizer']!=_model_identity(config['source'],reference=True)
                or manifest['alignment']!=header or header['context']!=evaluator.context
                or manifest['corpus_sha256']!=file_digest(config['selection'])
                or not re.fullmatch('[0-9a-f]{64}',manifest['reference_sha256'])):
            raise ValueError('native KL reference identity mismatch')
        verify_reference_policy(manifest.get('policy'),evaluator.policy,prepared=prepared_gpu is not None,
                                reference_policy_sha256=reference_policy_sha256)
        path = Path(reference['file'])
        if selection_reference is None and path.stat().st_size>=LARGE_REFERENCE_BYTES:
            selection_reference = _SelectionReference(path,manifest,stack)
        evaluator.selection_reference = selection_reference
        evaluator.reference_manifest = manifest
        if evaluator.reference_digest(path,manifest)!=manifest['reference_sha256']:
            raise ValueError('native KL reference identity mismatch')
    return evaluator
