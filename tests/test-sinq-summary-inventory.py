"""Only authenticated five-file closures can be reused."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer.resources import canonical_json, file_digest
from tools.sinq.optimizer.selection import signed, verify_result, type_file
from tools.sinq.optimizer.selector import direct_recipe


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root/'best.gguf'
        self.model.write_bytes(b'gguf')
        (self.root/'best.sinq.json').write_bytes(b'{}')
        (self.root/'best.types.txt').write_bytes(b'types')
        rows = dict(rows_sha256='c'*64)
        parity = dict(status='PASS',model_sha256=file_digest(self.model),score=.5,
                      canonical=rows,confirmation=rows)
        (self.root/'final-selection-parity.json').write_bytes(canonical_json(parity))
        report = signed(dict(identity='run',directory=str(self.root),delta=0.,winner_full_kld=.5,
                        stock_full_kld=.5,files={p.name:file_digest(p) for p in self.root.iterdir()}))
        self.marker = self.root/'selection.json'
        self.marker.write_bytes(canonical_json(report))

    def test_inventory_and_tamper(self):
        verify_result(self.root,'run',4096)
        with self.assertRaises(ValueError):
            verify_result(self.root,'wrong',4096)
        with self.assertRaises(ValueError):
            verify_result(self.root,'run',100)
        for p in list(self.root.iterdir()):
            data = p.read_bytes()
            stat = p.stat()
            p.write_bytes(b'x'+data[1:])
            os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            with self.assertRaises(ValueError):
                verify_result(self.root,'run',4096)
            p.write_bytes(data)
            other = self.root.parent/(self.root.name+'.partial')
            p.rename(other)
            try:
                with self.assertRaises(ValueError):
                    verify_result(self.root,'run',4096)
            finally:
                other.rename(p)
        (self.root/'unexpected').mkdir()
        with self.assertRaises(ValueError):
            verify_result(self.root,'run',4096)

    def test_recipe_and_types(self):
        a = dict(generator='sinq',strength=.5,iterations=16,strip_width=32)
        b = dict(a,strength=.75)
        recipe = direct_recipe(dict(a=b,b=a,c=None))
        self.assertEqual(recipe['defaults'],a)
        self.assertEqual(recipe['targets']['include'],['a','b'])
        self.assertEqual(recipe['overrides'],[dict(selector=dict(tensor='a'),parameters=b)])
        for item in (None,dict(a,strength=0),dict(a,generator='awq')):
            with self.assertRaises(ValueError):
                direct_recipe(dict(a=item))
        self.assertEqual(type_file({'x.y':'Q4_K','a':'F32'}),b'^a$=f32\n^x\\.y$=q4_k\n')
        for name in ('a=b','a b'):
            with self.assertRaises(ValueError):
                type_file({name:'F32'})


if __name__=='__main__':
    unittest.main()
