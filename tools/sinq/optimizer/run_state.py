"""Fail-closed selection run identities and crash-released exclusive ownership."""
from contextlib import contextmanager
import os
from pathlib import Path
from .resources import atomic_write,canonical_json,digest,file_digest,reject_alias
from .implementation import implementation_fingerprint,native_runtime_fingerprint


CHECKPOINT_VERSION = 3
LADDER_VERSION = 1


def selection_identity(config, *, stock_baseline, reference, corpus, priority_order,
                       generation_identity, evaluators, binaries, verified_inputs=None, selection_reference=None):
    """Immutable prefix identity. Budget and growing bank snapshots belong to attempts."""
    from .kl import SCREENING_VERSION
    paths = dict(source=config['source'],selection=config['selection'],stock_baseline=stock_baseline,
                 reference_manifest=reference['manifest'])
    paths.update({k:config[k] for k in ('final_test','imatrix','stock') if k in config})
    if 'types' in config['allocation']:
        paths['types'] = config['allocation']['types']
    fingerprint = verified_inputs.fingerprint if verified_inputs is not None else file_digest
    bindings = {k:fingerprint(p) for k,p in sorted(paths.items())}
    if selection_reference is None:
        bindings['reference'] = fingerprint(reference['file'])
    else:
        from .schemas import read_json
        bindings['reference'] = selection_reference.check(reference['file'],read_json(reference['manifest'],max_bytes=64<<20))
    body = dict(schema_version=3,kind='sinq-selection-run',config_sha256=digest(config),
                bindings=bindings,
                corpus_sha256=digest(corpus),generation_identity_sha256=generation_identity,
                evaluator_policies_sha256=digest(evaluators),priority_order_sha256=digest(priority_order),
                checkpoint_version=CHECKPOINT_VERSION,ladder_version=LADDER_VERSION,
                screening_version=SCREENING_VERSION,implementation=implementation_fingerprint(),
                native_runtime=native_runtime_fingerprint(binaries))
    body['checksum'] = digest(body)
    return body


def checkpoint(identity, budget, attempt, snapshot, progress):
    """Bind ordered progress to the exact registry view used for the decision."""
    from .schemas import parse_budget
    if type(attempt) is not int or attempt<1:
        raise ValueError('invalid selection attempt')
    if (snapshot['generation_identity_sha256']!=identity['generation_identity_sha256'] or
            snapshot['registry_sha256']!=digest(snapshot['tensors']) or
            snapshot['checksum']!=digest({k:v for k,v in snapshot.items() if k!='checksum'})):
        raise ValueError('candidate registry identity mismatch')
    body = dict(schema_version=CHECKPOINT_VERSION,run_identity_sha256=identity['checksum'],
                budget=list(parse_budget(budget)),attempt=attempt,registry_sha256=snapshot['registry_sha256'],
                snapshot_sha256=snapshot['checksum'],progress=progress)
    body['checksum'] = digest(body)
    return body


def load_checkpoint(path,identity,snapshot,budget):
    from .schemas import read_json,parse_budget
    saved = read_json(path)
    if (saved.get('schema_version')!=CHECKPOINT_VERSION or saved.get('run_identity_sha256')!=identity['checksum']
            or saved.get('checksum')!=digest({k:v for k,v in saved.items() if k!='checksum'})
            or saved.get('snapshot_sha256')!=snapshot['checksum']
            or saved.get('registry_sha256')!=digest(snapshot['tensors'])
            or snapshot['checksum']!=digest({k:v for k,v in snapshot.items() if k!='checksum'})
            or snapshot['generation_identity_sha256']!=identity['generation_identity_sha256']):
        raise ValueError('selection checkpoint provenance mismatch')
    kind, amount = parse_budget(budget)
    if kind == 'count':
        check_progress(amount, saved['progress']['ledger'])
    return saved


def check_progress(count, ledger):
    from .selector import SCREEN
    if count is not None and count < sum(x['ctx_limit']==SCREEN and x['label']!='stock' for x in ledger):
        raise ValueError('budget smaller than committed progress')


def open_run(config,resume,identity,inputs,read_json):
    output=Path(config['output_directory']).resolve()
    reject_alias(output,inputs)
    if resume is not None:
        if Path(resume).resolve()!=output or not output.is_dir():
            raise ValueError('resume directory must be the existing configured output directory')
        path=output/'run-identity.json'
        if not path.is_file() or read_json(path)!=identity:
            raise ValueError('run resume identity mismatch; configuration, code, dependencies or inputs changed')
    else:
        if output.exists():raise FileExistsError('immutable output already exists')
        output.mkdir(parents=True,exist_ok=False)
        atomic_write(output/'run-identity.json',canonical_json(identity),max_bytes=1<<20)
    return output


open_selection=open_run


@contextmanager
def selection_lock(output,*,name='selection'):
    """OS locks release on process death, unlike a stale sentinel after a crash."""
    if name not in ('selection','generation'):raise ValueError('unknown run lock kind')
    path=Path(output)/(name+'.lock')
    if path.is_symlink() or (path.exists() and (path.stat().st_size>1 or path.stat().st_nlink>1)):
        raise ValueError('unsafe selection lock artifact')
    with path.open('a+b') as stream:
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        locked=False
        try:
            if os.name=='nt':
                import msvcrt
                try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                except OSError as error:raise RuntimeError('selection run is already active') from error
            else:
                import fcntl
                try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                except OSError as error:raise RuntimeError('selection run is already active') from error
            locked=True
            yield
        finally:
            if locked:
                stream.seek(0)
                if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
                else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
