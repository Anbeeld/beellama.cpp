"""Current optimizer contract tests, independent of model/checkpoint dependencies."""
import copy
from pathlib import Path
import sys
import unittest

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'gguf-py')]
from tools.sinq.optimizer.schemas import validate_config


def config():
    return dict(version=1, source='source.gguf', selection='selection.txt',
                allocation=dict(quant='Q4_K_M'), bin_dir='bin',
                execution=dict(backend='cpu', devices=[], context=64, batch=32, microbatch=16,
                               threads=2, cache_type_k='bf16', cache_type_v='bf16', flash_attention='on'),
                limits=dict(workspace_bytes=64<<20, max_output_bytes=128<<20, cache_bytes=64<<20,
                            scratch_bytes=128<<20, max_files=1024, timeout_seconds=120))



class ContractTests(unittest.TestCase):
    def test_immutable_inputs(self):
        data=config()
        before=copy.deepcopy(data)
        validated=validate_config(data)
        validated['execution']['devices'].append(3)
        self.assertEqual(data,before)

    def test_strict_fields_and_aliases(self):
        for change in (dict(version=True),dict(version=2),dict(stages=[]),dict(allocation={}),
                       dict(allocation=dict(quant='invalid')),dict(allocation=dict(quant='Q4_K',types='x')),
                       dict(reference={'file':'r'}),dict(final_test='./selection.txt'),dict(stock='source.gguf')):
            with self.subTest(change=change),self.assertRaises(ValueError):validate_config({**config(),**change})
        for key in config():
            data=config()
            del data[key]
            with self.assertRaises(ValueError):validate_config(data)

    def test_execution(self):
        c=config()
        for change in (dict(context=False),dict(batch=0),dict(microbatch=33),dict(threads=1025),
                       dict(cache_type_k='bad'),dict(flash_attention=True),dict(devices=[0]),
                       dict(backend='cuda'),dict(backend='cuda',devices=[0,0]),dict(mmq_precision='q8'),
                       dict(cuda_device=0),dict(context=float('inf'))):
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_config(dict(c,execution={**c['execution'],**change}))
        validate_config(dict(c,execution=dict(c['execution'],backend='cuda',devices=[0,1])))


if __name__=='__main__':unittest.main()
