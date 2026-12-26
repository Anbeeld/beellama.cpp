"""Bounded file bridge to the canonical C++ producer encoder and GGML decoder.

No quantization formulas/codecs are implemented in Python. GGUF matrices are
[output,input], all packed bytes immutable.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def file_sha256(path):
    from .resources import file_digest
    return file_digest(path)


def _thread_count(threads=None):
    value = (os.cpu_count() or 1) if threads is None else threads
    if type(value) is not int or not 1 <= value <= 1024:
        raise ValueError('threads must be an integer in 1..1024')
    return value


def _run(binary, args, timeout=300, *, threads=None):
    threads = _thread_count(threads)
    env = {**os.environ, 'OMP_NUM_THREADS': str(threads), 'MKL_NUM_THREADS': str(threads)}
    result = subprocess.run([str(Path(binary).resolve()), *map(str, args)], env=env,
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    if result.returncode:
        raise RuntimeError('native SINQ bridge failed: ' + result.stderr[-4000:])
    return json.loads(result.stdout)


def request(binary, config, directory, *, timeout=300):
    """Private temp request; filesystem outputs are managed by the native bridge."""
    config = dict(config)
    threads = _thread_count(config.get('threads'))
    config['threads'] = threads
    path = Path(directory) / 'request.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(config, stream, sort_keys=True, allow_nan=False)
    return _run(binary, [path], timeout, threads=threads)


def resolve_plan(binary, config, inventory, *, threads=None, timeout=300):
    """Use the direct quantizer's native selector/parameter resolver, without encoding."""
    with tempfile.TemporaryDirectory(prefix='sinq-resolve-') as temp:
        direct=Path(temp)/'config.json';tensors=Path(temp)/'inventory.json'
        direct.write_text(json.dumps(config,sort_keys=True,allow_nan=False),encoding='utf-8')
        tensors.write_text(json.dumps(inventory,sort_keys=True,allow_nan=False),encoding='utf-8')
        return _run(binary,['--plan-config',direct,tensors],threads=threads,timeout=timeout)


def copy_tensor_bytes(tensor, destination, *, max_bytes):
    if tensor.n_bytes > max_bytes:
        raise ValueError('source tensor exceeds configured budget')
    raw = np.asarray(tensor.data).view(np.uint8).reshape(-1)
    if len(raw) != tensor.n_bytes:
        raise ValueError('source tensor byte cardinality mismatch')
    from .resources import observe_phase
    with observe_phase('native_source_export') as measured, Path(destination).open('xb') as stream:
        for offset in range(0, len(raw), 1024 * 1024):
            block=raw[offset:offset + 1024 * 1024]
            stream.write(block)
            if measured is not None:measured['bytes_written']+=block.nbytes


def decode(binary, candidate, *, first_row=0, rows=None, workspace_bytes=64 << 20, threads=None):
    """Decode a validated Candidate's indivisible native payload/scale pair.

    Caller must obtain Candidate through CandidateStore.get(). Output contains
    effective FP32 weights and is bounded to one explicit row range.
    """
    shape = candidate.provenance['shape']
    rows = shape[0] - first_row if rows is None else rows
    if type(first_row) is not int or type(rows) is not int or first_row < 0 or rows < 1 or first_row + rows > shape[0]:
        raise ValueError('decode row range mismatch')
    # Native bridge accepts matrices with >=2 rows; decode a one-row tail via a
    # two-row overlapping slab, returning only the requested row.
    native_first, native_rows = first_row, rows
    if rows == 1:
        if shape[0] < 2:
            raise ValueError('native decode requires a matrix with at least two rows')
        native_first = min(first_row, shape[0] - 2)
        native_rows = 2
    with tempfile.TemporaryDirectory(prefix='sinq-native-decode-') as d:
        output = Path(d) / 'decoded.f32'
        config = dict(schema_version=2, operation='decode', codec=candidate.provenance['qtype'].lower(),
                      rows=native_rows, columns=shape[1], first_row=native_first,
                      payload=str(candidate.payload.resolve()), output=str(output),
                      workspace_bytes=workspace_bytes, max_output_bytes=workspace_bytes,
                      threads=_thread_count(threads))
        if candidate.scales is not None:
            config['scales'] = str(candidate.scales.resolve())
        request(binary, config, d)
        out = np.fromfile(output, dtype='<f4').reshape(native_rows, shape[1])
        return out[first_row - native_first:first_row - native_first + rows].copy()


def _validator(binary, *, threads=None, timeout=120):
    if not binary or not Path(binary).is_file():
        raise ValueError('a local native_loader (llama-sinq-model) is required')
    threads=_thread_count(threads)
    def validate(path):
        result=subprocess.run([str(Path(binary).resolve()),'--load-only',str(Path(path).resolve())],
            env={**os.environ,'OMP_NUM_THREADS':str(threads),'MKL_NUM_THREADS':str(threads)},
            capture_output=True,timeout=timeout)
        if result.returncode:
            raise RuntimeError('native loader rejected hybrid; exit '+str(result.returncode))
    return validate
