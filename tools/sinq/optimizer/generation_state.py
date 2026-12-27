"""Append-only, provenance-verified batch completions and decision snapshots."""
from contextlib import ExitStack
import os
from pathlib import Path
import gguf

from .cache import CandidateStore, sha
from .generate import (_fingerprint, _importance, _runtime_fingerprint, encode_batch,
                       preflight, provenance, source_identity)
from .kl import remaining_timeout
from .provenance import candidate_for
from .resources import portable_relpath, atomic_write, canonical_json, digest
from .run_state import implementation_fingerprint, open_run, selection_lock
from .schemas import parameters, read_json


def generation_identity(config, verified_inputs):
    paths = {key:config[key] for key in ('source','imatrix','native_bridge','stock_baseline_manifest') if key in config}
    bindings = {k:_fingerprint(path,verified_inputs) for k,path in paths.items()}
    identity = dict(schema_version=3,kind='sinq-generation-run',bindings=bindings,
                    native_source_sha256=source_identity(),implementation=implementation_fingerprint(),
                    native_runtime=_runtime_fingerprint(config['native_bridge'],verified_inputs),
                    threads=config['execution']['threads'],locks=config.get('locks',{}))
    identity['checksum'] = digest(identity)
    return identity


def run_generation(config,resume,proposals,verified_inputs=None):
    if verified_inputs is not None or os.name!='nt':
        return _run_generation(config,resume,proposals,verified_inputs)
    from .prepared import VerifiedInputs
    # Only guard acquisition may fall back to ordinary file hashing.
    with ExitStack() as stack:
        try:
            inputs=stack.enter_context(VerifiedInputs())
            inputs.fingerprint(config['source'])
            if 'imatrix' in config:
                inputs.fingerprint(config['imatrix'])
            path=Path(config['stock_baseline_manifest']).resolve()
            inputs.fingerprint(path)
            stock=read_json(path,max_bytes=64<<20)
            inputs.fingerprint((path.parent/stock['baseline_path']).resolve(),stock['baseline_sha256'])
            _runtime_fingerprint(config['native_bridge'],inputs)
        except OSError:
            stack.close()
            return _run_generation(config,resume,proposals,None)
        return _run_generation(config,resume,proposals,inputs)


def _common(detail, baseline, producer):
    n,k = detail['shape']
    return dict(source_sha256=baseline['source_sha256'], tensor_name=detail['name'], shape=[n,k],
                source_qtype=detail['source_qtype'], qtype=detail['qtype'],input_sha256=detail['source_sha256'],
                recipe_sha256=baseline['recipe_sha256'],imatrix_sha256=baseline['imatrix_sha256'],
                codec=dict(implementation='ggml',chunk_rows=max(1,(16384+k-1)//k),rows_per_expert=n),
                producer=producer)


class Registry:
    def __init__(self,output,store,identity,limits,details,common):
        self.output,self.store,self.identity,self.limits = output,store,identity,limits
        self.details,self.common = details,common
        self.entries = {name:{} for name in details}
        self.files = self.size = 0
        for path in output.iterdir():
            if path.name=='cache':
                continue
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink!=1:
                raise ValueError('unexpected generation artifact')
            self.files += 1
            self.size += path.stat().st_size
            if path.name.startswith('batch-'):
                batch = read_json(path)
                if (set(batch)!={'schema_version','identity','tensor','entries'} or batch['schema_version']!=1
                        or batch['identity']!=identity or path.name!='batch-'+digest(batch)+'.json'
                        or not batch['entries']):
                    raise ValueError('invalid batch completion identity')
                self.register(batch['tensor'],batch['entries'])
        self.check_budget(0,0)
        # A published decision must remain a subset of every later registry.
        for path in output.glob('snapshot-*.json'):
            saved = read_json(path,max_bytes=limits['max_output_bytes'])
            checksum = saved.pop('checksum',None)
            if (saved.get('schema_version')!=3 or saved.get('generation_identity_sha256')!=identity
                    or checksum!=digest(saved) or path.name!='snapshot-'+checksum+'.json'
                    or saved['registry_sha256']!=digest(saved['tensors']) or set(saved['tensors'])!=set(details)):
                raise ValueError('invalid generation snapshot identity')
            for name,record in saved['tensors'].items():
                entries = self.entries[name]
                if (entries.get(digest(None),{}).get('candidate_id')!=record['stock'] or
                        any(entries.get(digest(item['parameters']))!=item for item in record['candidates'])):
                    raise ValueError('missing completion for published snapshot')

    def check_budget(self,files,size):
        if (self.files+files+self.store.index_stats['files']>self.limits['max_files'] or
                self.size+size+self.store.index_stats['bytes']>self.limits['max_output_bytes']):
            raise ValueError('generation output resource budget exceeded')

    def publish(self,filename,value):
        path = self.output/filename
        data = canonical_json(value)
        if not path.exists():
            self.check_budget(1,len(data))
            self.files += 1
            self.size += len(data)
        atomic_write(path,data,max_bytes=self.limits['max_output_bytes'])

    def register(self,name,entries):
        if name not in self.entries:
            raise ValueError('unpermitted completion tensor')
        for entry in entries:
            if set(entry)!={'parameters','candidate_id'}:
                raise ValueError('invalid completion fields')
            spec = parameters(entry['parameters']) if entry['parameters'] is not None else None
            key = digest(spec)
            if key in self.entries[name]:
                raise ValueError('duplicate candidate completion')
            candidate = self.store.get(entry['candidate_id'],expected=provenance(self.common[name],spec))
            if spec is None and (candidate.scales or candidate.payload.name!=self.details[name]['stock_sha256']):
                raise ValueError('stock completion differs from locked allocation')
            self.entries[name][key] = entry

    def complete(self,name,specs,encode):
        missing, entries = [], []
        for spec in specs:
            if digest(spec) in self.entries[name]:
                continue
            # A crash can leave a complete descriptor before its batch marker.
            identity = self.store.root/'identities'/(digest(provenance(self.common[name],spec))+'.json')
            if identity.exists():
                candidate_id = sha(read_json(identity,max_bytes=256)['candidate_id'])
                if (self.store.root/'tensors'/(candidate_id+'.json')).exists():
                    entries.append(dict(parameters=spec,candidate_id=candidate_id))
                    continue
            missing.append(spec)
        if missing:
            ids = encode(missing)
            entries.extend(dict(parameters=spec,candidate_id=key) for spec,key in zip(missing,ids,strict=True))
        if entries:
            self.register(name,entries)
            batch = dict(schema_version=1,identity=self.identity,tensor=name,entries=entries)
            self.publish('batch-'+digest(batch)+'.json',batch)

    def snapshot(self,locks):
        tensors = {}
        for name,entries in self.entries.items():
            stock = entries[digest(None)]['candidate_id']
            candidates = [v for k,v in sorted(entries.items()) if v['parameters'] is not None]
            locked = locks.get(name)
            if name in locks and not isinstance(locked,str):
                entry = entries.get(digest(parameters(locked) if locked is not None else None))
                if entry is None:
                    raise ValueError('lock is absent from candidate registry')
                locked = entry['candidate_id']
            tensors[name] = dict(stock=stock,candidates=candidates,locked=locked)
        return tensors


def _admit(details, proposals, locks):
    if not proposals or set(locks)-details.keys():
        raise ValueError('missing proposals or unknown lock')
    groups = {name:{} for name in details}
    maps = []
    for proposal in proposals:
        if set(proposal)!=set(details):
            raise ValueError('incomplete or unknown proposal assignment')
        normalized = {}
        for name,value in proposal.items():
            if isinstance(value,str):
                normalized[name] = sha(value)
                continue
            spec = None if value is None else parameters(value)
            if spec is not None:
                if details[name]['shape'][1]%spec['strip_width']:
                    raise ValueError('strip width does not divide input dimension')
                group = (spec['strip_width'],spec['iterations'])
                groups[name].setdefault(group,{})[digest(spec)] = spec
            normalized[name] = spec
        maps.append(normalized)
    return groups,maps


def _run_generation(config,resume,proposals,verified_inputs=None):
    limits = config['limits']
    identity = generation_identity(config,verified_inputs)
    if resume is not None and read_json(Path(resume)/'run-identity.json')!=identity:
        raise ValueError('generation identity mismatch')
    inventory,baseline,stock = preflight(config,verified_inputs=verified_inputs)
    details = {k:v for k,v in inventory.items() if v['mutable']}
    locks = identity['locks']
    groups,maps = _admit(details,proposals,locks)
    producer = dict(binary_sha256=identity['bindings']['native_bridge'],source_sha256=identity['native_source_sha256'],
                    runtime_sha256=digest(identity['native_runtime']))
    common = {name:_common(detail,baseline,producer) for name,detail in details.items()}
    inputs = [config[k] for k in identity['bindings']]+[stock]
    output = open_run(config,resume,identity,inputs,read_json)
    cache = output/'cache'
    if cache.resolve()!=cache or cache.is_symlink():
        raise ValueError('generation requires a run-owned cache')
    with selection_lock(output,name='generation'), ExitStack() as stack:
        store = stack.enter_context(CandidateStore(cache,max_bytes=limits['cache_bytes'],
                                                   max_files=limits['max_files']).verified_session())
        registry = Registry(output,store,identity['checksum'],limits,details,common)

        def open_reader(path):
            reader = gguf.GGUFReader(path)
            stack.callback(reader.data._mmap.close)
            return reader,{t.name:t for t in reader.tensors}

        _,tensors = open_reader(config['source'])
        imatrix = config.get('imatrix')
        reader,index = open_reader(imatrix) if imatrix else (None,None)
        for name,detail in details.items():
            remaining_timeout(limits['timeout_seconds'],config.get('deadline_ns'))
            if verified_inputs is not None:
                verified_inputs.check()
            importance = _importance(imatrix,name,detail['shape'][1],reader=reader,tensors=index)

            def encode(specs):
                return encode_batch(config,store,tensors[name],importance,detail,common[name],specs)

            registry.complete(name,[None],encode)
            for specs in groups[name].values():
                registry.complete(name,list(specs.values()),encode)

        snapshot = registry.snapshot(locks)
        run = dict(schema_version=3,source_gguf=portable_relpath(config['source'],output),
                   source_sha256=baseline['source_sha256'],recipe_sha256=baseline['recipe_sha256'],
                   imatrix_sha256=baseline['imatrix_sha256'],producer=producer,cache='cache',
                   generation_identity_sha256=identity['checksum'],tensors=snapshot,registry_sha256=digest(snapshot),
                   inventory=inventory,stock_baseline=dict(manifest=portable_relpath(config['stock_baseline_manifest'],output),
                   manifest_sha256=identity['bindings']['stock_baseline_manifest'],baseline_sha256=baseline['baseline_sha256'],
                   recipe_sha256=baseline['recipe_sha256']))
        assignments = []
        for proposal in maps:
            assignment = {}
            for name,spec in proposal.items():
                key = spec if isinstance(spec,str) else registry.entries[name][digest(spec)]['candidate_id']
                candidate_for(run,store,name,key)
                assignment[name] = key
            assignments.append(assignment)
        run['assignments'] = assignments
        if (generation_identity(config,verified_inputs)!=identity or
                _fingerprint(stock,verified_inputs)!=baseline['baseline_sha256'] or
                _fingerprint(config['source'],verified_inputs)!=baseline['source_sha256']):
            raise ValueError('generation identity changed during execution')
        run['checksum'] = digest(run)
        registry.publish('snapshot-'+run['checksum']+'.json',run)
        return run
