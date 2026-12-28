"""Current optimizer contract tests, independent of model/checkpoint dependencies."""
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile
import unittest

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'gguf-py')]
from tools.sinq.optimizer.schemas import validate_config, load_config
from tools.sinq.optimizer.schemas import parameters, parse_budget


config = import_module('test-sinq-optimizer-contract').config


class ConfigTests(unittest.TestCase):
    def test_budget(self):
        for count in (1,2,5,6,7,10,26,50,10**9):
            self.assertEqual(parse_budget(str(count)),('count',count))
            self.assertEqual(parse_budget(count),('count',count))
        for value,seconds in [('1s',1),('3m',180),('15m',900),('30m',1800),('1h',3600),('2h',7200),('9223372036s',9223372036)]:
            self.assertEqual(parse_budget(value),('duration',seconds*10**9))
        for bad in ('quick','standard','thorough','0','-1','01','1.5','',0,-1,1.5,2**63,
                    'QUICK','0s',' 2m','2h ','02s','1.2s','1h2m','+1s','-1s','9223372037s','2562048h',True):
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'^invalid budget$'):parse_budget(bad)

    def test_parameters(self):
        for width in (4,8,16,32,64,128,256,512):
            for iterations in (4,8,16):
                spec=dict(generator='sinq',strip_width=width,iterations=iterations,strength=.5)
                self.assertEqual(parameters(spec),spec)
        for change in (dict(strip_width=12),dict(iterations=3),dict(strength=True),dict(strength=-.1),
                       dict(strength=1.1),dict(strength=float('nan')),dict(generator='awq'),dict(alpha=0)):
            with self.assertRaises(ValueError):parameters({**spec,**change})

    def test_paths_and_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'inputs.json'
            data=dict(config(),allocation=dict(types='types.txt'),reference=dict(file='ref',manifest='ref.json'))
            path.write_text(json.dumps(data))
            self.assertEqual(load_config(path)['allocation']['types'],str(path.parent.resolve()/'types.txt'))
            for value in ('{"version":1,"version":1}','{"x":1,"x":2}','NaN','Infinity','1e999'):
                path.write_text(value)
                from tools.sinq.optimizer.schemas import read_json
                with self.assertRaises(ValueError):read_json(path)

    def test_limits(self):
        c=config()
        for key in c['limits']:
            for value in (0,True,1.5,2**63):
                with self.assertRaises(ValueError):validate_config(dict(c,limits={**c['limits'],key:value}))
        c['limits']['workspace_bytes']=1<<30
        validate_config(c)
        c['limits']['workspace_bytes']+=1
        with self.assertRaisesRegex(ValueError,'native.*workspace'):validate_config(c)


if __name__=='__main__':unittest.main()
