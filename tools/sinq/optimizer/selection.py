"""Run ownership, incremental selection evidence and canonical publication."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

import gguf

from .assembly import assemble
from .baseline import resolve_stock
from .cache import CandidateStore
from .corpora import bind_corpora, load_corpora
from .generate import generate, preflight
from .generation_state import generation_identity, Registry, _common
from .implementation import implementation_fingerprint, native_runtime_fingerprint
from .kl import reference_bytes, _kl_evaluator, remaining_timeout, resolve_cuda_devices, score_rows, evaluation_id
from .model_audit import audit_assembled_model
from .native_codec import _validator, resolve_plan
from .prepared import PreparedAssembly
from .prepared_kl import DivergentPeerError, PreparedEvaluatorPool, PreparedGroupwiseEvaluator
from .provenance import candidate_for
from .resources import io_deadline, atomic_write, canonical_json, digest, file_digest
from .run_state import selection_identity, selection_lock
from .schemas import parse_budget, read_json
from .selector import CAPS, INSUFFICIENT_BUDGET, PRIORS, SCREEN, State, direct_recipe, ladder


def teacher_tokens(config, timer, vocab):
    corpus = Path(config['selection'])
    binary = Path(config['bin_dir'])/('llama-tokenize.exe' if os.name=='nt' else 'llama-tokenize')
    if binary.is_file():
        data = corpus.read_bytes().removesuffix(b'\n')
        # Some Windows builds exit successfully before flushing the last stdout buffer.
        for _ in range(3 if os.name=='nt' else 1):
            result = subprocess.run([str(binary),'-m',config['source'],'--no-escape','--no-parse-special',
                                     '--stdin','--ids','--show-count'],input=data,capture_output=True,
                                    check=True,timeout=timer.remaining())
            count = re.search(rb'(?m)^Total number of tokens: ([0-9]+)\r?$',result.stdout)
            if count and int(count[1])>=2:
                return int(count[1])
            if count or os.name!='nt' or (result.stdout and not result.stdout.startswith(b'[')):
                raise ValueError('invalid selection token count')
    # Byte fallback plus special tokens, capped by the native record budget.
    capacity = 1 + (config['limits']['max_output_bytes']-28)//(12+4*((vocab+1)//2))
    return min(corpus.stat().st_size+16, max(2,capacity))


class Budget:
    def __init__(self, value, start, timeout, clock=time.monotonic_ns):
        self.tier = parse_budget(value)
        self.start, self.clock, self.timeout = start, clock, timeout
        self.deadline = start+self.tier if isinstance(self.tier,int) else None
        self.slots = 1 if self.deadline else (2 if value=='quick' else 4)
        self.history, self.costs, self.bounds = [], [], {}

    def upper(self, kind):
        samples = [entry['seconds'] for entry in self.history+self.costs if entry['kind']==kind]
        return 1.25*max(samples[-8:]) if samples else self.bounds[kind]

    @contextmanager
    def measure(self, kind):
        start = self.clock()
        try:
            yield
        finally:
            self.costs.append(dict(kind=kind,seconds=(self.clock()-start)/1e9))

    def fits(self, batch, slots):
        if self.deadline is None:
            return True
        shutdown = self.upper('shutdown') if 'shutdown' in self.bounds else 0
        tail = self.upper('publish') + shutdown + slots*self.upper('full')
        return (self.deadline-self.clock())/1e9 >= batch+tail

    def calibrate(self, stock):
        # Older checkpoints only timed the native scorer inside canonical().
        seconds = max(stock.get('canonical_seconds',0),stock['wall_seconds'])
        self.bounds['full'] = max(self.bounds['full'],1.25*seconds)
        # Allow one cold generation for independent assembly, export and hashing.
        self.bounds['publish'] = max(self.bounds['publish'],1.35*seconds+self.bounds['generate'])
        self.capacity()

    def capacity(self):
        # A restored reservation or an unexpectedly slow screen can leave fewer slots.
        while self.slots > 1 and not self.fits(0,self.slots):
            self.slots -= 1
        return self.slots

    def admit(self, label, rung, count, *, generated=0):
        if self.deadline is None:
            return True
        mixed = rung in (2,4)
        batch = count*self.upper('screen') + (0 if mixed else (count-generated)*self.upper('generate'))
        if not self.fits(batch,self.slots):
            return False
        target = 4 if mixed else min(3,int(label[1:]))
        while self.slots < target and self.fits(batch,self.slots+1):
            self.slots += 1
        return not mixed or self.slots == 4

    def remaining(self):
        return remaining_timeout(self.timeout,self.deadline)


def signed(body):
    return dict(body,checksum=digest(body))


def checked(path, limit):
    if path.is_symlink() or path.stat().st_nlink!=1:
        raise ValueError('unsafe run artifact')
    data = read_json(path,max_bytes=limit)
    checksum = data.pop('checksum',None)
    if checksum!=digest(data):
        raise ValueError('invalid run artifact checksum')
    return dict(data,checksum=checksum)


def verify_result(directory, identity, limit):
    files = {'best.gguf','best.types.txt','best.sinq.json','final-selection-parity.json'}
    if directory.is_symlink() or {p.name for p in directory.iterdir()}!=files|{'selection.json'}:
        raise ValueError('unexpected result inventory')
    report = checked(directory/'selection.json',limit)
    if (report['identity']!=identity or report['directory']!=str(directory)
            or set(report['files'])!=files):
        raise ValueError('foreign result')
    for name in files:
        path = directory/name
        if (path.is_symlink() or path.stat().st_nlink!=1 or path.stat().st_size>limit
                or file_digest(path)!=report['files'][name]):
            raise ValueError('published file changed')
    parity = read_json(directory/'final-selection-parity.json',max_bytes=limit)
    if (parity['status']!='PASS' or parity['model_sha256']!=report['files']['best.gguf']
            or parity['score']!=report['winner_full_kld']
            or parity['confirmation']['rows_sha256']!=parity['canonical']['rows_sha256']
            or report['delta']!=report['winner_full_kld']-report['stock_full_kld']):
        raise ValueError('inconsistent selection parity')
    return report


def safety(winner, stock):
    delta = winner-stock
    warning = None
    if delta >= 0:
        warning = (f'WARNING: SINQ did not beat stock. Full KLD {winner!r}, stock {stock!r}, '
                   f'delta {delta:+.17g} nats/prediction')
    return dict(winner_full_kld=winner,stock_full_kld=stock,delta=delta,warning=warning)


def type_file(recipe):
    if any(re.search(r'[\s=]',n) for n in recipe):
        raise ValueError('unrepresentable tensor name')
    return ''.join('^'+re.escape(n)+'$='+q.lower()+'\n' for n,q in sorted(recipe.items())).encode()


class Run:
    def __init__(self, config, root, budget, start):
        self.config, self.root, self.budget = config,root,budget
        self.limits = config['limits']
        self.limit = self.limits['max_output_bytes']
        self.timer = Budget(budget,start,self.limits['timeout_seconds'])
        self.threads = config['execution']['threads']
        self.bank = root/'bank'
        self.baseline = root/'control'/'stock.json'
        self.stack = ExitStack()
        self.pool = self.prepared = self.snapshot = None
        self.resources = {}
        self.errors = []
        self.completed = []
        self.ledger = []
        self.generated = {}
        self.buffered = {}
        self.progress = root/'progress.json'
        self.attempt = 1
        suffix = '.exe' if os.name=='nt' else ''
        self.bins = {name:str(Path(config['bin_dir'])/('llama-'+name+suffix))
                     for name in ('quantize','perplexity','sinq-native','sinq-model','sinq-groupwise')}
        if not Path(self.bins['sinq-groupwise']).is_file():
            self.bins.pop('sinq-groupwise')
        self.generation = dict(config,stock_baseline_manifest=str(self.baseline),
                               native_bridge=self.bins['sinq-native'],output_directory=str(self.bank),
                               deadline_ns=self.timer.deadline)

    def save(self, path, value, immutable=True):
        atomic_write(path,canonical_json(value),max_bytes=self.limit,immutable=immutable)

    def bootstrap(self):
        c = self.config
        paths = [c[k] for k in ('source','selection','imatrix','final_test','stock') if k in c]
        if 'reference' in c:
            paths.append(c['reference']['manifest'])
        if 'types' in c['allocation']:
            paths.append(c['allocation']['types'])
        inputs = {p:file_digest(p) for p in paths}
        if 'reference' in c:
            path = c['reference']['file']
            inputs[path] = self.oracle.reference_digest(path,self.manifest)
        return dict(config=c,inputs=inputs,
                    runtime=native_runtime_fingerprint(self.bins),
                    implementation=implementation_fingerprint()['checksum'])

    def identity(self):
        return selection_identity(self.config,stock_baseline=self.baseline,reference=self.reference,
            selection_reference=self.oracle.selection_reference,
            corpus=self.corpus,priority_order=PRIORS,generation_identity=generation_identity(
                self.generation,None)['checksum'],evaluators=[self.oracle.policy,self.devices],binaries=self.bins)

    def admit_control(self, model, teacher, create):
        timer = self.timer
        # Cold estimates assume local NVMe at 1.5 GiB/s. Include authentication, stock,
        # screening, confirmation and parity reads. Measured phases supersede these.
        rate = 1536<<20
        scan, full = model/rate, teacher/rate
        creation = 120+2*full if create else 0
        timer.bounds.update(control=45+3*scan+2*full+creation,generate=90+2*scan,
                            screen=20+scan+full*min(1,SCREEN/self.config['execution']['context']),
                            full=30+scan+full,publish=45+3*scan+full,
                            shutdown=10*len(self.devices))
        prior = checked(self.progress,self.limit) if self.progress.exists() else None
        if prior and prior['host']==self.host():
            timer.history = prior['history']
        mandatory = timer.upper('control')
        if not prior or not prior['generated']:
            mandatory += timer.upper('generate')
        if not prior or not any(x['ctx_limit']==SCREEN for x in prior['ledger']):
            mandatory += timer.upper('screen')
        reopening = prior and prior['budget']==self.budget and (
            self.root/f"result-{prior['attempt']:06d}").is_dir()
        if not reopening and not timer.fits(mandatory,1):
            raise TimeoutError(INSUFFICIENT_BUDGET)

    def control(self):
        c, timer = self.config,self.timer
        execution = c['execution']
        self.devices = resolve_cuda_devices(execution['devices'],deadline_ns=timer.deadline,
            timeout=timer.timeout) if execution['devices'] else []
        ref = self.root/'control'/'teacher.bin'
        self.reference = c.get('reference',dict(file=str(ref),manifest=str(ref)+'.json'))
        create = 'reference' not in c and not Path(self.reference['manifest']).exists()
        if create:
            reader = gguf.GGUFReader(c['source'])
            try:
                vocab = len(reader.fields['tokenizer.ggml.tokens'].data)
            finally:
                reader.data._mmap.close()
            self.max_tokens = teacher_tokens(c,timer,vocab)
            teacher = reference_bytes(self.max_tokens,vocab)
            if teacher>self.limit:
                raise ValueError('teacher exceeds output budget')
        else:
            manifest = read_json(self.reference['manifest'],max_bytes=64<<20)
            if manifest.get('schema_version')!=2 or not isinstance(manifest.get('alignment'),dict):
                raise ValueError('invalid selection reference manifest')
            self.max_tokens = len(manifest['alignment']['tokens'])
            teacher = Path(self.reference['file']).stat().st_size
        self.admit_control(Path(c['source']).stat().st_size,teacher,create)
        kwargs = dict(max_tokens=self.max_tokens,deadline_ns=timer.deadline,resolved_devices=self.devices,
                      stack=self.stack)
        if not create:
            self.oracle = _kl_evaluator(c,reference=self.reference,**kwargs)
            self.manifest = self.oracle.reference_manifest
        initial = self.bootstrap()
        self.save(self.root/'inputs.json',initial)
        self.initial = initial
        if not self.baseline.exists():
            resolve_stock(c,self.baseline.parent,deadline_ns=timer.deadline)
        self.inventory,self.lock,self.stock = preflight(self.generation)
        expected_stock = Path(c.get('stock',self.baseline.parent/'stock.gguf'))
        if self.stock!=expected_stock or self.lock['quantizer_sha256']!=initial['runtime']['quantize']['executable']:
            raise ValueError('stock control identity mismatch')
        if 'final_test' in c:
            load_corpora(c['final_test'])
        self.model_size = Path(self.stock).stat().st_size + sum(
            2*d['shape'][1]+512 for d in self.inventory.values() if d['mutable'])
        mutable = [d for d in self.inventory.values() if d['mutable']]
        cache_min = sum(2*d['packed_bytes']+2*d['shape'][1] for d in mutable)
        if (cache_min > self.limits['cache_bytes'] or 10*len(mutable)+5 > self.limits['max_files']
                or self.model_size > min(self.limit,self.limits['scratch_bytes'])
                or self.limits['max_files'] < 5 or shutil.disk_usage(self.root).free < self.model_size):
            raise ValueError('insufficient selection resources')
        if create:
            oracle = _kl_evaluator(c,**kwargs)
            with tempfile.TemporaryDirectory(dir=ref.parent) as tmp:
                temp = Path(tmp)/ref.name
                manifest = oracle.create_reference(c['source'],c['selection'],temp)
                if ref.exists():
                    if file_digest(ref,allow_large_selection_reference=True)!=manifest['reference_sha256']:
                        raise ValueError('partial reference collision')
                else:
                    os.link(temp,ref)
                self.save(Path(self.reference['manifest']),manifest)
            self.oracle = _kl_evaluator(c,reference=self.reference,**kwargs)
            self.manifest = self.oracle.reference_manifest
        self.header = self.manifest['alignment']
        self.resources.update(model_bytes=self.model_size,minimum_cache_bytes=cache_min,
                              full_rows_upper=256*(len(self.header['tokens'])-1))
        if self.resources['full_rows_upper'] > self.limits['scratch_bytes']:
            raise ValueError('selection rows exceed scratch budget')
        self.corpus = bind_corpora(load_corpora(c['final_test']) if 'final_test' in c else None,
                                   self.header['tokens'])
        self.run = self.identity()
        self.save(self.root/'run-identity.json',self.run)
        self.restore()

    def host(self):
        import platform
        return digest([platform.node(),platform.processor(),self.devices,str(self.root),self.config])

    def checkpoint(self):
        self.save(self.progress,signed(dict(identity=self.run['checksum'],attempt=self.attempt,
            budget=self.budget,ledger=self.ledger,generated=self.generated,host=self.host(),
            slots=self.timer.slots,buffered=self.buffered,
            history=self.timer.history+self.timer.costs)),False)

    def cache(self):
        return CandidateStore(self.bank/'cache',max_bytes=self.limits['cache_bytes'],
                              max_files=self.limits['max_files']).verified_session()

    def restore(self):
        if self.progress.exists():
            prior = checked(self.progress,self.limit)
            if prior['identity']!=self.run['checksum']:
                raise ValueError('foreign checkpoint')
            self.attempt = prior['attempt']+1
            if self.timer.deadline:
                self.timer.slots = prior['slots']
            self.ledger,self.generated = prior['ledger'],prior['generated']
            self.buffered = prior['buffered']
            cap = CAPS.get(self.budget,5)
            if (any(x['rung']>cap for x in self.ledger)
                    or any(int(k[1:])>cap+1 for k in self.generated)):
                raise ValueError('budget smaller than committed progress')
            if self.generated:
                bank_identity = checked(self.bank/'run-identity.json',self.limit)
                if bank_identity!=generation_identity(self.generation,None):
                    raise ValueError('generation identity changed')
                with self.cache() as store:
                    for label,entry in sorted(self.generated.items()):
                        snapshot = checked(self.bank/('snapshot-'+entry['snapshot']+'.json'),self.limit)
                        if (snapshot['checksum']!=entry['snapshot']
                                or snapshot['generation_identity_sha256']!=self.run['generation_identity_sha256']
                                or digest(snapshot['tensors'])!=snapshot['registry_sha256']):
                            raise ValueError('generation snapshot mismatch')
                        if snapshot['assignments']!=[entry['assignment']] or snapshot['inventory']!=self.inventory:
                            raise ValueError('generation assignment changed')
                        self.snapshot = snapshot
                    details = {n:d for n,d in self.inventory.items() if d['mutable']}
                    common = {n:_common(d,self.lock,self.snapshot['producer']) for n,d in details.items()}
                    Registry(self.bank,store,bank_identity['checksum'],self.limits,details,common)
                    for item in self.ledger:
                        if item['label']=='stock':
                            continue
                        assignment = item['assignment']
                        if (assignment.keys()!=details.keys() or State.create(assignment,self.run['checksum']).state_id
                                != item['state_id']):
                            raise ValueError('inconsistent trial assignment')
                        for name,key in assignment.items():
                            candidate_for(self.snapshot,store,name,key)
            for key,peer in self.buffered.items():
                if key!=self.key(peer['state_id'],SCREEN) or peer['execution']['gpu'] not in self.devices[1:]:
                    raise ValueError('invalid pending peer')
                self.verify_rows(peer['execution'],SCREEN)
            for item in self.ledger:
                execution = item['execution']
                self.verify_rows(execution,item['ctx_limit'])
                if (item['score']!=execution['score']
                        or item['id']!=self.key(item['state_id'],item['ctx_limit'])):
                    raise ValueError('score evidence changed')
        for directory in sorted(self.root.glob('result-*')):
            result = verify_result(directory,self.run,self.limit)
            if (not self.ledger or result['ledger']!=self.ledger[:len(result['ledger'])]
                    or result['stock']!=self.lock or result['stock_full_kld']!=self.ledger[0]['score']):
                raise ValueError('inconsistent result checkpoint')
            parity = read_json(directory/'final-selection-parity.json',max_bytes=self.limit)
            self.verify_device(parity['confirmation'],0)
            self.verify_rows(parity['canonical'],0)
            self.completed.append(result)

    def verify_device(self, execution, limit):
        if execution['ctx_limit']!=limit:
            raise ValueError('score limit changed')
        if execution['gpu']==self.oracle.gpu:
            return
        probe = execution.get('equivalence_probe')
        if (limit<=0 or execution['gpu'] not in self.devices[1:] or not isinstance(probe,dict)
                or probe.get('origin')!=self.oracle.gpu or probe.get('peer')!=execution['gpu']
                or not {'score','scored_predictions','rows_sha256'}<=probe.keys()):
            raise ValueError('unqualified score device')

    def verify_rows(self, execution, limit):
        self.verify_device(execution,limit)
        rows = Path(execution['token_output'])
        if not rows.resolve().is_relative_to(self.root) or rows.is_symlink() or rows.stat().st_nlink!=1:
            raise ValueError('foreign score rows')
        metrics = score_rows(rows,self.header,limit)
        if any(execution[k]!=v for k,v in metrics.items()):
            raise ValueError('score rows changed')

    def buffer_peer(self,state,limit,execution):
        self.verify_device(execution,limit)
        key = self.key(state.state_id,limit)
        self.buffered[key] = dict(state_id=state.state_id,execution=execution)
        self.checkpoint()

    def retry(self,count,limit):
        if self.timer.deadline:
            cost = count*self.timer.bounds['screen' if limit else 'full']
            if not self.timer.fits(cost,self.timer.slots if limit else 0):
                raise TimeoutError('insufficient reserve for prepared retry')

    def key(self,state_id,limit):
        return evaluation_id(state_id,self.manifest,self.manifest['corpus_sha256'],
                             self.oracle.policy,self.run['checksum'],limit)

    def generate(self,label,spec):
        if label in self.generated:
            entry = self.generated[label]
            if digest(spec)!=entry['spec']:
                raise ValueError('proposal order changed')
            return entry['assignment']
        with self.timer.measure('generate'):
            self.snapshot = generate(self.generation,[spec],resume=self.bank if self.bank.exists() else None)
        assignment, = self.snapshot['assignments']
        self.generated[label] = dict(spec=digest(spec),assignment=assignment,snapshot=self.snapshot['checksum'])
        self.checkpoint()
        return assignment

    def canonical(self,model,state_id,limit):
        rows = self.work/(uuid4().hex+'.tsv')
        self.oracle.evaluate(model,self.config['selection'],self.reference['file'],ctx_limit=limit,
            state_id=state_id,implementation=self.run['checksum'],manifest_path=self.reference['manifest'],
            token_output=rows,force=True)
        return dict(self.oracle.last_execution,token_output=str(rows),model_sha256=file_digest(model))

    def assemble(self,model,assignment,store):
        if assignment.keys()!=self.snapshot['tensors'].keys():
            raise ValueError('incomplete candidate map')
        for name,key in assignment.items():
            candidate_for(self.snapshot,store,name,key)

        def validate(path):
            audit_assembled_model(path,self.config['source'],self.baseline,store,assignment,
                                  threads=self.threads,prepared=self.prepared)
            _validator(self.bins['sinq-model'],threads=self.threads,timeout=self.timer.remaining())(path)

        return assemble(self.config['source'],model,store,assignment,stock_baseline=self.baseline,
                        max_output_bytes=self.limit,threads=self.threads,native_validate=validate,
                        prepared=self.prepared)

    def start_worker(self,index):
        oracle = self.oracle if index==0 else _kl_evaluator(self.config,max_tokens=self.max_tokens,
            selection_reference=self.oracle.selection_reference,
            reference=self.reference,prepared_gpu=index,reference_policy_sha256=digest(self.oracle.policy),
            resolved_devices=self.devices,deadline_ns=self.timer.deadline)
        worker = PreparedGroupwiseEvaluator(oracle,self.bins['sinq-groupwise'],self.config['selection'],
            self.reference['file'],native_loader=self.bins['sinq-model'],reference_policy=self.oracle.policy,
            manifest_path=self.reference['manifest'])
        stock = {n:v['stock'] for n,v in self.snapshot['tensors'].items()}
        return worker.start(self.prepared,self.store,stock,self.work/f'worker-{index}-{uuid4().hex}',
                            run=self.snapshot,max_output_bytes=self.limit)

    def worker_resources(self, size):
        # Dense K and V cache, private FP32 scales and a batch of full logits.
        scales = sum(4*d['shape'][1] for d in self.inventory.values() if d['mutable'])
        kv = sum(2*self.oracle.context*d['shape'][0] for d in self.inventory.values()
                 if d['block_kind']=='full_attention' and d['role'] in ('attn_k','attn_v','attn_qkv'))
        logits = 4*self.oracle.batch*self.header['vocabulary']
        required = self.model_size+scales+kv+logits
        probe = subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.free',
                                '--format=csv,noheader,nounits'],check=True,capture_output=True,
                               timeout=min(15,self.timer.remaining()))
        free = {}
        for line in probe.stdout.decode().splitlines():
            uuid,mib = line.split(',')
            if uuid in free:
                raise ValueError('ambiguous GPU memory inventory')
            free[uuid] = int(mib)<<20
        self.resources.update(worker_bytes=required,free_gpu_bytes={g['uuid']:free.get(g['uuid'],0)
                                                                   for g in self.devices})
        if any(free.get(g['uuid'],0)<required for g in self.devices):
            raise ValueError('insufficient GPU memory for prepared model and context')
        scratch = size*(self.model_size+(1<<20)+self.resources['full_rows_upper'])+self.model_size
        if scratch > min(self.limits['scratch_bytes'],shutil.disk_usage(self.root).free):
            raise ValueError('insufficient scratch for resident workers')
        if size>1 and any((d['name'],d['driver'])!=(self.devices[0]['name'],self.devices[0]['driver'])
                          for d in self.devices):
            raise ValueError('incompatible prepared peer hardware')
        if os.name=='nt':
            import ctypes
            # MEMORYSTATUSEX has two DWORDs followed by seven DWORDLONGs.
            status = (ctypes.c_uint64*8)()
            status[0] = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) or status[2]<size*logits:
                raise ValueError('insufficient aggregate worker RAM')

    def qualify(self,stack):
        if not self.devices:
            return
        try:
            if os.name!='nt' or 'sinq-groupwise' not in self.bins:
                raise ValueError('prepared runtime or mandatory Windows guards unavailable')
            size = len(self.devices)
            if size*self.threads > (os.cpu_count() or 1):
                raise ValueError('aggregate worker threads exceed host capacity')
            self.worker_resources(size)
            self.prepared = stack.enter_context(PreparedAssembly(self.config['source'],self.baseline,
                                                                 threads=self.threads))
            self.pool = PreparedEvaluatorPool(size,self.start_worker,buffer=self.buffer_peer,retry=self.retry)
            stack.callback(self.pool.close)
        except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
            self.errors.append(str(error))

    def dispatch(self,trials,limit):
        if self.pool:
            for worker in self.pool.workers:
                if worker:
                    worker.run,worker.store = self.snapshot,self.store
            try:
                yield from self.pool.evaluate([t.state for t in trials],limit)
                return
            except DivergentPeerError:
                raise
            except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as error:
                if isinstance(error,ValueError) and not any(word in str(error) for word in (
                        'prepared message','mutable inventory','prepared execution','cross-device')):
                    raise
                self.errors.extend(self.pool.failures)
                self.errors.append(str(error))
                self.pool.close()
                self.pool = None
                remaining = sum(self.key(t.state.state_id,limit) not in self.records for t in trials)
                if self.timer.deadline:
                    # Cold canonical assembly can cost much more than a delta.
                    self.timer.bounds['full'] = max(self.timer.bounds['full'],self.timer.upper('full'))
                    required = (remaining+(self.timer.slots if limit else 0))*self.timer.bounds['full']
                    if not self.timer.fits(required,0):
                        raise TimeoutError('insufficient canonical fallback reserve') from error
        for trial in trials:
            if self.key(trial.state.state_id,limit) in self.records:
                continue
            with tempfile.TemporaryDirectory(dir=self.work) as tmp:
                model = Path(tmp)/'candidate.gguf'
                self.assemble(model,dict(trial.state.assignment),self.store)
                yield self.canonical(model,trial.state.state_id,limit)

    def commit(self,label,rung,ordinal,state_id,assignment,execution):
        limit = execution['ctx_limit']
        self.verify_device(execution,limit)
        key = self.key(state_id,limit)
        peer = self.buffered.get(key)
        if peer is not None and peer['execution']['rows_sha256']!=execution['rows_sha256']:
            raise ValueError('divergent buffered peer result')
        record = dict(label=label,rung=rung,ordinal=ordinal,state_id=state_id,assignment=assignment,
                      ctx_limit=limit,score=execution['score'],execution=execution,id=key)
        if assignment:
            for name,candidate in assignment.items():
                candidate_for(self.snapshot,self.store,name,candidate)
        self.buffered.pop(key,None)
        self.ledger.append(record)
        self.records[key] = record
        self.checkpoint()

    def evaluate(self,trials,limit):
        pending = [t for t in trials if self.key(t.state.state_id,limit) not in self.records]
        if pending:
            with self.cache() as self.store:
                for t in pending:
                    for n,k in t.state.assignment:
                        candidate_for(self.snapshot,self.store,n,k)
                # Freeze the replay set before live workers buffer out-of-order results.
                replay = dict(self.buffered)
                stream = self.dispatch([t for t in pending if self.key(t.state.state_id,limit) not in replay],limit)
                for trial in pending:
                    key = self.key(trial.state.state_id,limit)
                    if key in replay:
                        execution = replay[key]['execution']
                    else:
                        with self.timer.measure('screen' if limit else 'full'):
                            execution = next(stream)
                    if execution['ctx_limit']!=limit:
                        raise ValueError('score limit changed')
                    self.commit(trial.label,trial.rung,trial.ordinal,trial.state.state_id,
                                dict(trial.state.assignment),execution)
                if next(stream,None) is not None:
                    raise ValueError('extra score response')
        return [self.records[self.key(t.state.state_id,limit)]['score'] for t in trials]

    def export(self,directory,assignment,store):
        specs = {}
        inventory = []
        for n,key in sorted(assignment.items()):
            candidate = candidate_for(self.snapshot,store,n,key)
            d = self.inventory[n]
            if candidate.scales:
                specs[n] = candidate.provenance['generator']
            inventory.append(dict(name=n,rows=d['shape'][0],columns=d['shape'][1],
                                  qtype=d['qtype'].lower(),source_type=d['source_qtype'].lower()))
        recipe = direct_recipe(specs)
        self.save(directory/'best.sinq.json',recipe)
        atomic_write(directory/'best.types.txt',type_file(self.lock['recipe']),max_bytes=self.limit)
        resolved = resolve_plan(self.bins['sinq-native'],recipe,inventory,threads=self.threads,
                                timeout=self.timer.remaining())['tensors']
        if len(resolved)!=len(specs) or {t['name']:t['parameters'] for t in resolved}!=specs:
            raise ValueError('direct recipe resolution differs from winner')
        argv = [self.bins['quantize'],'--pure','--tensor-type-file','best.types.txt',
                '--sinq-config','best.sinq.json']
        if 'imatrix' in self.config:
            argv.extend(['--imatrix',self.config['imatrix']])
        return argv+['--max-buffer-size',str(self.limits['workspace_bytes']//(1<<20)),
                     self.config['source'],'reproduced.gguf','Q8_0',str(self.threads)]

    def publish(self,winner,report):
        directory = self.root/f'result-{self.attempt:06d}'
        staging = self.work/'publish'
        staging.mkdir()
        assignment = dict(winner.state.assignment)
        confirmation = self.records[self.key(winner.state.state_id,0)]['execution']
        model = staging/'best.gguf'
        with self.timer.measure('publish'), self.cache() as store:
            model_hash = self.assemble(model,assignment,store)
            replay = self.export(staging,assignment,store)
            canonical = self.canonical(model,winner.state.state_id,0)
            if (any(confirmation[k]!=canonical[k] for k in ('score','scored_predictions','rows_sha256'))
                    or canonical['model_sha256']!=model_hash
                    or file_digest(confirmation['token_output'])!=canonical['rows_sha256']):
                raise ValueError('independent full selection parity mismatch')
            parity = dict(status='PASS',model_sha256=model_hash,score=canonical['score'],
                          scored_predictions=canonical['scored_predictions'],rows_sha256=canonical['rows_sha256'],
                          confirmation=confirmation,canonical=canonical)
            self.save(staging/'final-selection-parity.json',parity)
            files = {p.name:file_digest(p) for p in staging.iterdir()}
            if self.identity()!=self.run or self.bootstrap()!=self.initial or file_digest(self.stock)!=self.lock['baseline_sha256']:
                raise ValueError('selection inputs changed before publication')
            if files['best.gguf']!=model_hash or any(file_digest(staging/name)!=value for name,value in files.items()):
                raise ValueError('publication inputs changed')
        self.checkpoint()
        elapsed = (self.timer.clock()-self.timer.start)/1e9
        result = signed(dict(report,**safety(canonical['score'],self.ledger[0]['score']),
            identity=self.run,attempt=self.attempt,budget=self.budget,directory=str(directory),
            winner=winner.label,assignment=assignment,files=files,replay_argv=replay,
            ledger=self.ledger,limits=self.limits,resources=self.resources,stock=self.lock,registry=self.snapshot['checksum'],
            costs=self.timer.costs,prior_costs=self.timer.history,elapsed_seconds=elapsed,
            cleanup_overshoot_seconds=0.,fallbacks=self.errors))
        self.timer.remaining()
        self.save(staging/'selection.json',result)
        self.timer.remaining()
        if directory.exists():
            raise FileExistsError('immutable result collision')
        staging.rename(directory)
        return result

    def execute(self):
        with self.timer.measure('control'):
            self.control()
            if (self.completed and self.completed[-1]['budget']==self.budget
                    and self.completed[-1]['attempt']==self.attempt-1):
                self.timer.remaining()
                return self.completed[-1]
            self.work = self.root/('attempt-'+uuid4().hex)
            self.work.mkdir()
            self.records = {x['id']:x for x in self.ledger}
            if not self.ledger:
                state_id = self.lock['baseline_sha256']
                start = self.timer.clock()
                stock = self.canonical(self.stock,state_id,0)
                stock['canonical_seconds'] = (self.timer.clock()-start)/1e9
                self.commit('stock',0,0,state_id,{},stock)
            if (self.ledger[0]['label']!='stock' or self.ledger[0]['ctx_limit']!=0
                    or self.ledger[0]['state_id']!=self.lock['baseline_sha256']):
                raise ValueError('missing full stock evidence')
        if self.timer.deadline:
            self.timer.calibrate(self.ledger[0]['execution'])
        self.checkpoint()
        committed = {x['label'] for x in self.ledger if x['ctx_limit']==SCREEN}
        if self.buffered:
            for label,entry in self.generated.items():
                state = State.create(entry['assignment'],self.run['checksum'])
                if self.key(state.state_id,SCREEN) in self.buffered:
                    committed.add(label)

        def admit(label,rung,count):
            if self.timer.deadline and rung in (1,3,5):
                end = int(label[1:])
                labels = [f'G{i}' for i in range(end-count+1,end+1)]
                pending = [k for k in labels if k not in committed]
                if pending:
                    return self.timer.admit(label,rung,len(pending),
                                            generated=sum(k in self.generated for k in pending))
            if label in committed:
                # Restore the actual reserve of a partial duration prefix.
                if self.timer.deadline and not self.timer.fits(0,self.timer.slots):
                    raise TimeoutError('insufficient confirmation reserve')
                return True
            return self.timer.admit(label,rung,count)

        with ExitStack() as stack:
            self.qualify(stack)
            confirmed = {x['state_id']:x['score'] for x in self.ledger
                         if x['ctx_limit']==0 and x['label']!='stock'}
            winner,report = ladder(self.inventory,self.run['checksum'],self.budget,self.generate,
                                   self.evaluate,admit,self.timer.capacity,confirmed)
            if self.pool:
                self.errors.extend(self.pool.failures)
            with self.timer.measure('shutdown'):
                stack.close()
        self.prepared = None
        return self.publish(winner,report)


def select(config,output,budget,start=None):
    root = Path(output).absolute()
    if root.resolve()!=root or root.is_symlink():
        raise ValueError('output must be a private run directory')
    root.mkdir(parents=True,exist_ok=True)
    with selection_lock(root):
        if not (root/'inputs.json').exists() and any(p.name!='selection.lock' and not re.fullmatch(
                r'interrupted-[a-f0-9]{32}\.json',p.name) for p in root.iterdir()):
            raise ValueError('unowned output directory')
        for p in root.iterdir():
            if p.is_symlink() or p.resolve()!=p:
                raise ValueError('unsafe run path')
        run = Run(config,root,budget,time.monotonic_ns() if start is None else start)
        try:
            with run.stack, io_deadline(run.timer.deadline):
                return run.execute()
        except BaseException:
            if run.timer.deadline is not None:
                now = run.timer.clock()
                run.save(root/('interrupted-'+uuid4().hex+'.json'),dict(
                    budget=budget,elapsed_seconds=(now-run.timer.start)/1e9,
                    cleanup_overshoot_seconds=max(0,now-run.timer.deadline)/1e9,
                    costs=run.timer.costs,stop_reason='expired' if now>=run.timer.deadline else 'interrupted'))
            raise
