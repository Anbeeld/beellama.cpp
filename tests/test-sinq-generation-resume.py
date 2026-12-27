"""Recovery from interrupted native batches and damaged receipts."""
from importlib import import_module
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer import native_codec, generation_state
from tools.sinq.optimizer.generate import generate
from tools.sinq.optimizer.resources import file_digest


@unittest.skipUnless(os.environ.get('SINQ_NATIVE_BIN'),'native binaries required')
class Resume(unittest.TestCase):
    setUp = import_module('test-sinq-generation-input-session').GenerationSessionTests.setUp

    def test_partial_tensor_recovery_completed_reuse_and_mismatch(self):
        real = native_codec.request
        seen = []
        def interrupt(binary,request,directory,**kwargs):
            seen.append(file_digest(request['weights']))
            if len(seen)==4:
                raise TimeoutError('interrupted after second stock')
            return real(binary,request,directory,**kwargs)

        with patch.object(native_codec,'request',side_effect=interrupt):
            with self.assertRaises(TimeoutError):
                generate(self.config,self.proposals)
            self.assertEqual(len(list(self.output.glob('batch-*'))),3)
            result = generate(self.config,self.proposals,resume=self.output)
            self.assertEqual(seen[4:],[seen[3]])
            self.assertEqual(result,generate(self.config,self.proposals,resume=self.output))
            self.assertEqual(len(seen),5)
        with self.assertRaisesRegex(ValueError,'identity'):
            generate(dict(self.config,execution=dict(threads=3)),self.proposals,resume=self.output)
        with self.assertRaisesRegex(ValueError,'identity'):
            self.imatrix.write_bytes(b'changed')
            generate(self.config,self.proposals,resume=self.output)

    def test_cross_drive_snapshot_resume(self):
        with patch('os.path.relpath',side_effect=ValueError('different drives')):
            first = generate(self.config,self.proposals)
            self.assertEqual(first['source_gguf'],str(Path(self.config['source']).resolve()))
            self.assertEqual(first['stock_baseline']['manifest'],self.config['stock_baseline_manifest'])
            self.assertEqual(first,generate(self.config,self.proposals,resume=self.output))

    def test_descriptor_before_completion_and_cache_ownership(self):
        with patch.object(generation_state.Registry,'publish',side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                generate(self.config,self.proposals)
        with patch.object(native_codec,'request',wraps=native_codec.request) as calls:
            generate(self.config,self.proposals,resume=self.output)
            self.assertEqual(calls.call_count,3)
        actual = Path.is_symlink
        with patch.object(Path,'is_symlink',lambda p:p==self.output/'cache' or actual(p)):
            with self.assertRaisesRegex(ValueError,'run-owned'):
                generate(self.config,self.proposals,resume=self.output)
        blob = next((self.output/'cache/blobs').iterdir())
        data = blob.read_bytes()
        blob.write_bytes(bytes([data[0]^1])+data[1:])
        with self.assertRaises(ValueError):
            generate(self.config,self.proposals,resume=self.output)

    def test_missing_resume_and_unregistered_lock(self):
        with self.assertRaises(FileNotFoundError):
            generate(self.config,self.proposals,resume=self.output)
        with self.assertRaisesRegex(ValueError,'lock'):
            generate(dict(self.config,locks={self.names[0]:dict(self.proposals[0][self.names[0]],strength=.2)}),
                     self.proposals)


if __name__=='__main__':
    unittest.main()
