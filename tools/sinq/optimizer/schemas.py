"""Strict selector input and native numerical policy."""
import copy
import json
import math
import re
from pathlib import Path

DEFAULT_BUDGET = '6'
NATIVE_QTYPES=frozenset(('Q2_K','Q3_K','Q4_K','Q5_K','Q4_0','Q4_1','IQ1_S','IQ1_M','IQ2_XXS','IQ2_XS','IQ2_S',
    'IQ3_XXS','IQ3_S','IQ4_XS','IQ4_NL','Q5_0','Q5_1','Q6_K','Q8_0'))


def _fields(value,required=(),optional=(),label='config'):
    if not isinstance(value,dict):raise ValueError(label+' must be an object')
    missing=set(required)-value.keys();unknown=value.keys()-set(required)-set(optional)
    if missing or unknown:raise ValueError(f'{label}: missing {sorted(missing)}; unknown {sorted(unknown)}')


def _text(v,label):
    if not isinstance(v,str) or not v.strip() or '\x00' in v:raise ValueError(label+' must be nonempty text')
    return v


def _integer(v,label,minimum=1):
    if type(v) is not int or not minimum<=v<=2**63-1:raise ValueError(label+' must be a bounded integer')
    return v


def _number(v,label,low=0,high=1):
    if type(v) not in (int,float) or not low<=v<=high or not math.isfinite(v):raise ValueError(label+' must be finite in range')
    return float(v) if v else 0.0


def _choice(v,choices,label):
    if not isinstance(v,str) or v not in choices:raise ValueError(label+' must be one of '+str(sorted(choices)))
    return v

def parameters(value,*,partial=False):
    required=() if partial else ('generator','strip_width','iterations','strength')
    _fields(value,required,('generator','strip_width','iterations','strength'),'parameters')
    p=copy.deepcopy(value)
    if 'generator' in p:_choice(p['generator'],('sinq',),'generator')
    for key,allowed in [('strip_width',(4,8,16,32,64,128,256,512)),('iterations',(4,8,16))]:
        if key in p and (type(p[key]) is not int or p[key] not in allowed):raise ValueError('unsupported '+key)
    if 'strength' in p:p['strength']=_number(p['strength'],'strength')
    return p


def _unique_object(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('duplicate JSON field: '+k)
        result[k]=v
    return result


def read_json(path,*,max_bytes=8<<20):
    p=Path(path)
    if p.stat().st_size>max_bytes:raise ValueError('JSON byte budget exceeded')
    return json.loads(p.read_text(encoding='utf-8'),parse_float=_finite_float,object_pairs_hook=_unique_object,parse_constant=_finite_float)


def native_kl_execution(value):
    """Native KL numerical policy; CPU remains the default, CUDA is explicit/full-only."""
    _fields(value,(),('backend','cuda_device','gpu_layers','cache_type_k','cache_type_v',
        'flash_attention','cublas_compute_type','mmq_precision'),'native KL execution')
    p=copy.deepcopy(value)
    _choice(p.setdefault('backend','cpu'),('cpu','cuda'),'backend')
    for name in ('cache_type_k','cache_type_v'):
        _choice(p.setdefault(name,'f16'),('f32','f16','bf16'),'native '+name)
    _choice(p.setdefault('flash_attention','auto'),('on','off','auto'),'flash_attention')
    _choice(p.setdefault('cublas_compute_type','auto'),('auto','f32','f16','bf16'),'cublas_compute_type')
    _choice(p.setdefault('mmq_precision','auto'),('auto','q4','q8'),'mmq_precision')
    if p['backend']=='cuda':
        if 'cuda_device' not in p:raise ValueError('CUDA requires an explicit cuda_device index')
        validate_device(p['cuda_device'])
        if p.setdefault('gpu_layers','all')!='all':raise ValueError('CUDA KL requires full model offload')
    elif 'cuda_device' in p or 'gpu_layers' in p or p['cublas_compute_type']!='auto' or p['mmq_precision']!='auto':
        raise ValueError('CPU execution cannot request CUDA placement/compute controls')
    return p



FTYPES = frozenset("""Q1_0 Q2_0 PQ2_0 PTQ1_0 Q4_0 Q4_1 MXFP4_MOE Q5_0 Q5_1 IQ2_XXS IQ2_XS IQ2_S IQ2_M IQ1_S IQ1_M TQ1_0 TQ2_0 Q2_K Q2_K_S IQ3_XXS IQ3_S IQ3_M Q3_K IQ3_XS Q3_K_S Q3_K_M Q3_K_L IQ4_NL IQ4_XS Q4_K Q4_K_S Q4_K_M Q5_K Q5_K_S Q5_K_M Q6_K Q8_0 F16 BF16 F32 COPY""".split())


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('nonfinite JSON number')
    return value


def parse_budget(value):
    """Return a candidate count or a duration in nanoseconds, tagged by kind."""
    try:
        if type(value) is int:
            return 'count', _integer(value, 'budget')
        if isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*[smh]?', value):
            if value[-1] in 'smh':
                ns = int(value[:-1]) * {'s': 1, 'm': 60, 'h': 3600}[value[-1]] * 10**9
                return 'duration', _integer(ns, 'budget nanoseconds')
            return 'count', int(value)
    except ValueError as error:
        raise ValueError('invalid budget') from error
    raise ValueError('invalid budget')


def validate_device(device):
    if isinstance(device, str) and re.fullmatch(
            r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', device):
        return
    if _integer(device, 'CUDA index', 0) > 2**31-1:
        raise ValueError('invalid CUDA index')


def validate_config(value, *, base_dir='.'):
    _fields(value, ('version','source','allocation','selection','bin_dir','execution','limits'),
            ('imatrix','stock','reference','final_test'))
    c = copy.deepcopy(value)
    if _integer(c['version'], 'version') != 1:
        raise ValueError('unsupported selector version')
    paths = []

    def resolve(obj, key):
        path = (Path(base_dir) / _text(obj[key], key)).resolve()
        if any(path == p or (path.exists() and p.exists() and path.samefile(p)) for p in paths):
            raise ValueError('aliased selector input: ' + key)
        paths.append(path)
        obj[key] = str(path)

    for key in ('source','selection','bin_dir','imatrix','stock','final_test'):
        if key in c:
            resolve(c, key)
    if 'reference' in c:
        _fields(c['reference'], ('file','manifest'))
        for key in ('file','manifest'):
            resolve(c['reference'], key)
    allocation = c['allocation']
    _fields(allocation, (), ('quant','types'))
    if len(allocation) != 1:
        raise ValueError('choose exactly one allocation')
    if 'types' in allocation:
        resolve(allocation, 'types')
    else:
        allocation['quant'] = _choice(_text(allocation['quant'], 'quant').upper(), FTYPES, 'quant')

    e = c['execution']
    counts = ('context','batch','microbatch','threads')
    _fields(e, (*counts,'backend','devices','cache_type_k','cache_type_v','flash_attention'),
            ('cublas_compute_type','mmq_precision'))
    for key in counts:
        if _integer(e[key],key) > (1024 if key == 'threads' else 2**31-1):
            raise ValueError('invalid ' + key)
    if e['microbatch'] > e['batch']:
        raise ValueError('microbatch exceeds batch')
    devices = e['devices']
    if not isinstance(devices,list) or bool(devices) != (e['backend']=='cuda'):
        raise ValueError('devices must match execution backend')
    for device in devices:
        validate_device(device)
    if len({str(device).lower() for device in devices}) != len(devices):
        raise ValueError('duplicate CUDA device')
    policy = {k:v for k,v in e.items() if k not in counts and k != 'devices'}
    if devices:
        policy['cuda_device'] = devices[0]
    native_kl_execution(policy)
    limits = c['limits']
    _fields(limits, ('workspace_bytes','max_output_bytes','cache_bytes','scratch_bytes','max_files','timeout_seconds'))
    for key, count in limits.items():
        _integer(count, key)
    if not 1<<20 <= limits['workspace_bytes'] <= 1<<30:
        raise ValueError('native quantizer workspace must be 1 MiB to 1 GiB')
    return c


def load_config(path):
    return validate_config(read_json(path), base_dir=Path(path).resolve().parent)
