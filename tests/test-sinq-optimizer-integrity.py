"""Audit regressions: exact run assignments and CLI-level selection failure recovery."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import struct
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gguf-py')]
import gguf
import numpy as np
from tools.sinq.optimizer import cli, schemas
from tools.sinq.optimizer.cache import CandidateStore
from tools.sinq.optimizer.resources import canonical_json,digest,file_digest
from tools.sinq.optimizer.schemas import validate_config
spec=importlib.util.spec_from_file_location('cache_fixture',ROOT/'tests/test-sinq-candidate-cache.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.d=Path(self.temp.name)
        self.source=self.d/'source.gguf';self.names=['blk.0.ffn_up.weight','blk.0.ffn_gate.weight']
        w=gguf.GGUFWriter(self.source,'qwen35')
        values=np.ones((2,256),dtype='<f2')
        for name in self.names:w.add_tensor(name,values)
        w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
        run_dir=self.d/'run';self.store=CandidateStore(run_dir/'cache');records={};self.ids={}
        self.source_hash=file_digest(self.source)
        for name in self.names:
            p=fixture.provenance(name);p.update(source_sha256=self.source_hash,input_sha256=hashlib.sha256(values.tobytes()).hexdigest())
            ordinary=self.store.put(p,bytes(352),np.ones(256,dtype='<f2').tobytes())
            stock=self.store.put(dict(p,sinq=None,generator={'generator':'stock'}),bytes(352))
            self.ids[name]={'ordinary':ordinary,'stock':stock}
            records[name]={'stock':stock,'selected':ordinary,'candidates':[{'candidate_id':ordinary}]}
        self.run=dict(schema_version=2,source_gguf='../source.gguf',source_sha256=self.source_hash,
            cache='cache',recipe_sha256=p['recipe_sha256'],imatrix_sha256=None,tensors=records)
    def test_artifact_json_rejects_duplicates_and_nonfinite(self):
        for text in ('{"schema_version":2,"schema_version":2}', '{"score":NaN}', '{"score":Infinity}'):
            path=self.d/'invalid.json';path.write_text(text,encoding='utf-8')
            with self.assertRaises(ValueError):schemas.read_json(path)

    def test_exact_current_run_candidate_binding(self):
        from tools.sinq.optimizer.provenance import candidate_for
        name=self.names[0];key=self.ids[name]['ordinary']
        self.assertEqual(candidate_for(self.run,self.store,name,key).candidate_id,key)
        with self.assertRaisesRegex(ValueError,'permitted'):
            candidate_for(self.run,self.store,self.names[1],key)
        p=dict(self.store.get(key).provenance);p['generator']=dict(p['generator'],strength=.5)
        p['sinq']=dict(p['sinq'],strength=.5)
        unlisted=self.store.put(p,bytes(352),np.ones(256,dtype='<f2').tobytes())
        with self.assertRaisesRegex(ValueError,'permitted'):
            candidate_for(self.run,self.store,name,unlisted)

    def test_assignment_lock(self):
        from tools.sinq.optimizer.provenance import candidate_for
        name=self.names[0]
        self.run['tensors'][name]['locked']=self.ids[name]['stock']
        with self.assertRaisesRegex(ValueError,'locked'):
            candidate_for(self.run,self.store,name,self.ids[name]['ordinary'])

    def test_default_budget(self):
        with patch.object(cli,'load_config'), patch('tools.sinq.optimizer.selection.select') as select, redirect_stdout(io.StringIO()):
            select.return_value = dict(warning=None,winner='G1',winner_full_kld=1,stock_full_kld=1,
                                       delta=0,stop_reason='budget',directory='run')
            self.assertEqual(cli.main(['inputs','--output','run']),0)
            self.assertEqual(select.call_args.args[2],'6')

    def test_strict_cli(self):
        from contextlib import redirect_stderr
        for argv in (['generate','--config','foo'],['select','--budget','6'],
                     ['inputs','--out','run','--budget','6'],
                     ['inputs','--output','run','--budget','6','--budget','8'],
                     ['inputs','--output','run','--budget','6','--output','run']):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                cli.main(argv)

    def test_run_ownership_lock_releases_after_process_death(self):
        from tools.sinq.optimizer.run_state import selection_lock
        code=('import sys\nfrom tools.sinq.optimizer.run_state import selection_lock\n'
              'with selection_lock(sys.argv[1]):\n print("locked",flush=True)\n sys.stdin.read()\n')
        process=subprocess.Popen([sys.executable,'-c',code,str(self.d)],cwd=ROOT,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(),'locked')
            with self.assertRaisesRegex(RuntimeError,'already active'):
                with selection_lock(self.d):pass
        finally:
            process.kill();process.wait(timeout=10)
            for stream in (process.stdin,process.stdout,process.stderr):stream.close()
        with selection_lock(self.d):pass


if __name__=='__main__':unittest.main()
