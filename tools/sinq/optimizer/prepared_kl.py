"""Minimal Python owner for the opt-in native persistent CUDA evaluator.

The canonical assembler and original NativeKLEvaluator process remain independent
oracles. This path never decodes quantized weights or implements model math here.
"""
from contextlib import ExitStack
import json
from contextvars import copy_context
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import gguf
from .resources import canonical_json, digest, observe_phase, peak_rss_bytes
from .implementation import native_runtime_fingerprint
from .prepared import VerifiedInputs


from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import uuid4
from .kl import remaining_timeout, score_rows, verify_reference_policy
from .provenance import candidate_for
from .schemas import read_json
from .selector import SCREEN, State


def wire(message):
    data = canonical_json(message)
    if len(data) > 1 << 20:
        raise ValueError('prepared message exceeds 1 MiB')
    return data + b'\n'


def attest(text, gpu, total):
    counts = re.findall(r'offloaded (\d+)/(\d+) layers to GPU', text)
    devices = re.findall(r'using device (CUDA\d+) \([^\n]+?\) \(([0-9a-fA-F:.]+)\)', text)
    if (not counts or tuple(map(int, counts[-1])) != (total,total) or total <= 0
            or devices != [('CUDA0',gpu['pci_bus_id'])]):
        raise RuntimeError('prepared CUDA full-offload/physical GPU attestation mismatch')


def validate_reference_evidence(manifest, *, policy, header, source_sha256, tokenizer):
    """Retain the canonical evaluator's reference/model and CUDA-origin gates."""
    if (manifest.get('schema_version')!=2 or manifest.get('policy')!=policy or
            manifest.get('alignment')!=header or manifest.get('source_sha256')!=source_sha256 or
            manifest.get('tokenizer')!=tokenizer):
        raise ValueError('prepared reference source/tokenizer/alignment/policy mismatch')
    evidence=manifest.get('execution_evidence',{})
    if (not policy.get('gpu') or evidence.get('gpu')!=policy['gpu'] or
            any(type(evidence.get(k)) is not int or evidence[k]<=0 for k in ('offloaded_layers','total_layers'))
            or evidence['offloaded_layers']!=evidence['total_layers']):
        raise ValueError('prepared CUDA reference origin lacks matching GPU attestation')
    return evidence['total_layers']


class PreparedGroupwiseEvaluator:
    def __init__(self, oracle, executable, corpus, reference, *, native_loader, reference_policy=None, manifest_path=None):
        if oracle.gpu is None:raise ValueError('prepared groupwise evaluator requires CUDA; CPU fallback forbidden')
        self.oracle=oracle
        self.native_loader=native_loader
        self.executable=Path(executable).resolve()
        self.corpus=Path(corpus).resolve();self.reference=Path(reference).resolve()
        self.runtime=native_runtime_fingerprint({'prepared_evaluator':self.executable})
        self.reference_policy=oracle.policy if reference_policy is None else reference_policy
        self.sidecar = Path(manifest_path) if manifest_path else self.reference.with_suffix(self.reference.suffix+'.json')
        verify_reference_policy(self.reference_policy,oracle.policy,prepared=True,
                                reference_policy_sha256=digest(self.reference_policy))
        if any(oracle.execution[k] != v for k,v in [('cache_type_k','bf16'),('cache_type_v','bf16'),('flash_attention','on')]):
            raise ValueError('prepared execution requires BF16 caches and flash attention')
        self.policy={**oracle.policy,'reference_origin_policy_sha256':digest(self.reference_policy),'prepared_runtime':self.runtime,
            'prepared_semantics':'private-f32-diagonals-canonical-identity-elision-context-rebuilt-per-score-v2',
            'oracle_policy':oracle.policy}
        self.stack=None;self.proc=None;self.last_execution=None

    def start(self, prepared, store, assignment, output, *, run, max_output_bytes, verified_inputs=None):
        if not 1 <= len(assignment) <= 10000 or assignment.keys()!=run['tensors'].keys():
            raise ValueError('invalid mutable inventory')
        wire({'tensors':sorted(assignment)})
        for name,key in assignment.items():
            candidate_for(run,store,name,key)
        self.run=run
        from .assembly import assemble
        from .kl import _header, _model_identity
        if self.stack is not None:raise RuntimeError('prepared evaluator already active')
        self.stack=ExitStack()
        try:
            self.inputs=self.stack.enter_context(VerifiedInputs(verified_inputs))
            self.prepared=prepared;self.store=store
            self.output=Path(output)
            self.output.mkdir(parents=True,exist_ok=False)
            if self.oracle.selection_reference is None:
                self.inputs.fingerprint(self.reference)
            elif self.oracle.selection_reference.guard is None:
                from .trusted_reference import GuardedFile
                self.stack.enter_context(GuardedFile(self.reference))
            self.inputs.fingerprint(self.sidecar)
            self.inputs.fingerprint(self.corpus)
            self.inputs.fingerprint(self.executable)
            for role in self.runtime.values():
                for name,expected in role.items():
                    path=(self.executable if name=='executable' else self.executable.parent.parent/name)
                    if name.startswith('bin/'):path=self.executable.parent/name[4:]
                    self.inputs.fingerprint(path,expected)
            self.manifest=read_json(self.sidecar,max_bytes=64<<20)
            self.header=_header(self.reference,self.oracle.max_tokens)
            self.total=validate_reference_evidence(self.manifest,policy=self.reference_policy,header=self.header,
                source_sha256=prepared.manifest['source_sha256'],tokenizer=_model_identity(prepared.source,reference=True,reader=prepared.reader))
            reference_hash = (self.inputs.fingerprint(self.reference) if self.oracle.selection_reference is None
                              else self.oracle.reference_digest(self.reference,self.manifest))
            if (reference_hash!=self.manifest['reference_sha256']
                    or self.inputs.fingerprint(self.corpus)!=self.manifest['corpus_sha256']):
                raise ValueError('prepared reference policy/content mismatch')
            self.active=dict(assignment)
            starting=(self.output/'starting.gguf').resolve()
            # Never overwrite a prior attempt: canonical starting output is new.
            if starting.exists():raise FileExistsError('prepared runtime attempt directory already used')
            assemble(prepared.source,starting,store,assignment,stock_baseline=prepared.stock_baseline,
                prepared=prepared,native_validate=self.validator,threads=prepared.threads,max_output_bytes=max_output_bytes)
            self.starting_sha256=self.inputs.fingerprint(starting)
            self.log=(self.output/'native.log').open('xb')
            self.stack.callback(self.log.close)
            args=[str(self.executable),'-m',str(starting),'-f',str(self.corpus),'--ppl-full',
                '-c',str(self.oracle.context),'-b',str(self.oracle.batch),'-ub',str(self.oracle.microbatch),
                '-t',str(self.oracle.threads),'-tb',str(self.oracle.threads),'-ngl','999',
                '-ctk','bf16','-ctv','bf16','-fa','on','--no-warmup','--split-mode','none',
                '--fit','off','--verbose','--device','CUDA0','--kl-divergence',
                '--kl-divergence-base',str(self.reference)]
            self.command=args;self.messages=queue.Queue()
            self.proc=subprocess.Popen(args,env=self.oracle._environment(),stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=self.log,bufsize=0)
            self.stack.callback(self._stop)
            def read_messages():
                try:
                    for line in self.proc.stdout:
                        if line.startswith(b'SINQ_RESPONSE '):self.messages.put(json.loads(line[14:]))
                except Exception as error:self.messages.put(error)
                finally:self.messages.put(EOFError('native prepared evaluator exited'))
            self.reader=threading.Thread(target=read_messages,daemon=True);self.reader.start()
            self._send({'tensors':sorted(assignment)})
            message=self._receive()
            if (not isinstance(message,dict) or type(message.get('protocol_version')) is not int or message['protocol_version']<2 or
                    message.get('status')!='READY' or message.get('mutable_tensors')!=len(assignment) or
                    message.get('topology')!='private-f32-diagonals-canonical-identity-elision-context-rebuilt-per-score'):
                raise RuntimeError('native setup/graph semantics protocol mismatch')
            self.log.flush()
            text=(self.output/'native.log').read_text(errors='replace')
            attest(text,self.oracle.gpu,self.total)
            return self
        except BaseException:
            self.close();raise

    @property
    def validator(self):
        from .native_codec import _validator
        # Independent ordinary native loader, not the persistent adapter.
        return _validator(self.native_loader,threads=self.oracle.threads,timeout=self.timeout())

    def _send(self,message):
        data = wire(message)
        proc = self.proc
        errors = []

        def write():
            try:
                if proc.stdin.write(data)!=len(data):
                    raise OSError('short prepared request')
                proc.stdin.flush()
            except OSError as error:
                errors.append(error)

        timeout = min(10,self.timeout()) if message.get('operation')=='close' else self.timeout()
        writer = threading.Thread(target=write,daemon=True)
        writer.start()
        writer.join(timeout)
        if writer.is_alive():
            proc.kill()
            proc.wait(timeout=5)
            writer.join(timeout=5)
            raise TimeoutError('prepared request write timeout')
        if errors:
            raise errors[0]

    def timeout(self):
        return remaining_timeout(self.oracle.timeout,self.oracle.deadline_ns)

    def _receive(self):
        try:message=self.messages.get(timeout=self.timeout())
        except queue.Empty as error:raise TimeoutError('prepared native score exceeded timeout') from error
        if isinstance(message,Exception):raise RuntimeError('prepared native process failed; see run-owned native.log') from message
        return message

    def request(self, state, ctx_limit):
        if self.stack is None:
            raise RuntimeError('prepared evaluator not active')
        self.inputs.check()
        self.prepared.check()
        assignment = dict(state.assignment)
        if assignment.keys() != self.active.keys():
            raise ValueError('mutable assignment allocation changed')
        updates = []
        for name,key in assignment.items():
            c = candidate_for(self.run,self.store,name,key)
            if self.active[name] != key:
                updates.append(dict(name=name,payload=str(c.payload.resolve()),
                                    scales=str(c.scales.resolve()) if c.scales else None,
                                    qtype=int(gguf.GGMLQuantizationType[c.provenance['qtype']])))
        request_id = uuid4().hex
        rows = self.output/(request_id+'.tsv')
        message = dict(operation='score',request_id=request_id,updates=updates,
                       ctx_limit=ctx_limit,token_output=str(rows.resolve()))
        wire(message)
        return message, assignment

    def score(self, request):
        message, assignment = request
        started = time.perf_counter()
        with observe_phase('prepared_native_candidate'):
            self._send(message)
            result = self._receive()
        if (not isinstance(result,dict) or result.get('status')!='PASS'
                or result.get('request_id')!=message['request_id']
                or type(result.get('ctx_limit')) is not int or result['ctx_limit']!=message['ctx_limit']
                or type(result.get('scored_predictions')) is not int):
            raise RuntimeError('prepared native result identity mismatch')
        rows = Path(message['token_output'])
        if rows.is_symlink() or rows.stat().st_nlink!=1:
            raise ValueError('invalid worker rows')
        metrics = score_rows(rows,self.header,message['ctx_limit'])
        if metrics['scored_predictions']!=result['scored_predictions']:
            raise RuntimeError('prepared prediction count mismatch')
        self.inputs.check()
        self.prepared.check()
        self.last_execution = dict(metrics,command=self.command,gpu=self.oracle.gpu,
            offloaded_layers=self.total,total_layers=self.total,token_output=str(rows),
            starting_model_sha256=self.starting_sha256,request_id=message['request_id'],
            wall_seconds=time.perf_counter()-started,changed_tensors=len(message['updates']),
            native_process_peak_working_set_bytes=peak_rss_bytes(self.proc.pid))
        self.active = assignment
        return self.last_execution

    def evaluate(self, state, ctx_limit=0):
        request = self.request(state,ctx_limit)
        try:
            return self.score(request)['score']
        except BaseException:
            self.close()
            raise

    def _stop(self):
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    self._send({'operation':'close'})
                    proc.wait(timeout=min(10,self.timeout()))
                except (OSError,TimeoutError,subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait(timeout=5)
        finally:
            for stream in (proc.stdin,proc.stdout):
                if stream:
                    stream.close()
            if hasattr(self,'reader'):
                self.reader.join(timeout=5)
                if self.reader.is_alive():
                    raise RuntimeError('worker reader did not exit')
            self.proc = None

    def close(self):
        if self.stack is not None:
            self.stack.close()
            self.stack = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


class DivergentPeerError(RuntimeError):
    pass


class PreparedEvaluatorPool:
    """Only the coordinator builds deltas, handles retries, and commits evidence."""

    def __init__(self, count, start, *, buffer=None, retry=None):
        if count < 1:
            raise ValueError('empty prepared pool')
        self.start = start
        self.buffer = buffer
        self.retry = retry
        self.workers = [None]*count
        self.failures = []
        self.completions = []

    def _worker(self, index):
        if self.workers[index] is None:
            if not index:
                self.workers[index] = self.start(index)
                return self.workers[index]
            origin_worker = self._worker(0)
            worker = self.start(index)
            try:
                stock = State.create(worker.active,'stock')
                try:
                    origin = origin_worker.score(origin_worker.request(stock,SCREEN))
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as error:
                    self._invalidate(0,error)
                    raise
                peer = worker.score(worker.request(stock,SCREEN))
                fields = ('score','scored_predictions','rows_sha256')
                if any(origin[k]!=peer[k] for k in fields):
                    raise DivergentPeerError('divergent peer screen')
                worker.equivalence_probe = dict(origin=origin['gpu'],peer=peer['gpu'],
                                                **{k:peer[k] for k in fields})
            except BaseException:
                worker.close()
                raise
            self.workers[index] = worker
        return self.workers[index]

    def _invalidate(self, index, error):
        self.failures.append(dict(worker=index,reason=str(error)))
        worker = self.workers[index]
        if worker is not None:
            worker.close()
            self.workers[index] = None

    def _wave(self, states, limit):
        pending = dict(enumerate(states))
        results = {}
        for attempt in range(2):
            if attempt and self.retry:
                self.retry(len(pending),limit)
            failed = {}
            with ThreadPoolExecutor(max_workers=len(pending)) as executor:
                tasks = {}
                # Peer startup may reset the origin to stock. Build its candidate delta last.
                for index in sorted(pending,key=lambda i:i==0):
                    state = pending[index]
                    try:
                        worker = self._worker(index)
                        request = worker.request(state,limit)
                        tasks[executor.submit(copy_context().run,worker.score,request)] = index
                    except DivergentPeerError:
                        raise
                    except (RuntimeError,OSError,subprocess.SubprocessError) as error:
                        self._invalidate(index,error)
                        if attempt:
                            raise
                        failed[index] = state
                for future in as_completed(tasks):
                    index = tasks[future]
                    try:
                        results[index] = future.result()
                        if index:
                            results[index] = dict(results[index],equivalence_probe=self.workers[index].equivalence_probe)
                        self.completions.append(states[index].state_id)
                    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as error:
                        self._invalidate(index,error)
                        if attempt:
                            raise RuntimeError('prepared retry failed') from error
                        failed[index] = states[index]
                    else:
                        if self.buffer and index:
                            self.buffer(states[index],limit,results[index])
            if not failed:
                return [results[i] for i in range(len(states))]
            pending = dict(sorted(failed.items()))

    def evaluate(self, states, ctx_limit):
        size = len(self.workers) if ctx_limit else 1
        for offset in range(0,len(states),size):
            yield from self._wave(states[offset:offset+size],ctx_limit)

    def close(self):
        with ExitStack() as stack:
            for worker in self.workers:
                if worker is not None:
                    stack.callback(worker.close)
        self.workers = [None]*len(self.workers)
