"""Deterministic thread-budget propagation at native boundaries."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'gguf-py'))
import numpy as np
from tools.sinq.optimizer import kl, native_codec, schemas


def load_test(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tests' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ThreadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / 'binary'
        self.binary.write_bytes(b'synthetic')
        self.candidate = types.SimpleNamespace(
            provenance={'shape': [2, 4], 'qtype': 'Q4_K', 'input_sha256': 'weights'},
            payload=self.root / 'payload', scales=None)

    def assert_env(self, env, threads):
        self.assertEqual(env['OMP_NUM_THREADS'], str(threads))
        self.assertEqual(env['MKL_NUM_THREADS'], str(threads))

    def test_request_threads_reach_json_and_subprocess_environment(self):
        with patch.object(native_codec.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='{}')) as run:
            native_codec.request(self.binary, {'threads': 7}, self.root)
        self.assertEqual(json.loads((self.root / 'request.json').read_text())['threads'], 7)
        self.assert_env(run.call_args.kwargs['env'], 7)

    def test_bridge_defaults_to_all_logical_cpus(self):
        with patch.object(native_codec.os, 'cpu_count', return_value=5), patch.object(native_codec.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='{}')) as run:
            native_codec.request(self.binary, {}, self.root)
        self.assertEqual(json.loads((self.root / 'request.json').read_text())['threads'], 5)
        self.assert_env(run.call_args.kwargs['env'], 5)

    def test_decode_threads_reach_request(self):
        def request(binary, config, directory):
            self.assertEqual(config['threads'], 7)
            np.zeros((2, 4), dtype='<f4').tofile(config['output'])
        with patch.object(native_codec, 'request', side_effect=request):
            self.assertEqual(native_codec.decode(self.binary, self.candidate, threads=7).shape, (2, 4))

    def test_kl_threads_bind_policy_flags_and_environment(self):
        evaluator = kl.NativeKLEvaluator(self.binary, threads=7)
        self.assertEqual(evaluator.policy['threads'], 7)
        with patch.object(kl.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as run:
            evaluator._run('model', 'corpus', 'reference', 'tokens')
        args = run.call_args.args[0]
        for flag in ('-t', '-tb'):
            self.assertEqual(args[args.index(flag) + 1], '7')
        self.assert_env(run.call_args.kwargs['env'], 7)
        with patch.object(kl.os, 'cpu_count', return_value=5):
            self.assertEqual(kl.NativeKLEvaluator(self.binary).policy['threads'], 5)

    def test_kl_rejects_invalid_threads(self):
        for threads in (0, -1, 1025, True, 1.5):
            with self.subTest(threads=threads), self.assertRaises(ValueError):
                kl.NativeKLEvaluator(self.binary, threads=threads)

    def test_schema_thread_bounds(self):
        fixture = load_test('test-sinq-optimizer-contract')
        for threads in (1, 1024):
            config = fixture.config(); config['execution']['threads'] = threads
            self.assertEqual(schemas.validate_config(config)['execution']['threads'], threads)
        for threads in (0, -1, 1025, True, 1.5):
            config = fixture.config(); config['execution']['threads'] = threads
            with self.subTest(threads=threads), self.assertRaises(ValueError):
                schemas.validate_config(config)

    def test_loader_threads_reach_environment(self):
        with patch.object(native_codec.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as run:
            native_codec._validator(self.binary, threads=7)('hybrid')
        self.assert_env(run.call_args.kwargs['env'], 7)


if __name__ == '__main__': unittest.main()
