"""Bounded generation input authentication and imatrix-reader lifetimes."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gguf-py')]
import gguf
import numpy as np
from tools.sinq.optimizer import generate as generation,prepared,generation_state


def write_imatrix(path,names):
    writer=gguf.GGUFWriter(path,'imatrix')
    writer.add_array('imatrix.datasets',['synthetic'])
    writer.add_uint32('imatrix.chunk_count',1)
    writer.add_uint32('imatrix.chunk_size',2)
    for name in names:
        writer.add_tensor(name+'.in_sum2',np.full(256,4,dtype='<f4'))
        writer.add_tensor(name+'.counts',np.array([2],dtype='<f4'))
    writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_tensors_to_file();writer.close()


class ImportanceReaderTests(unittest.TestCase):
    def test_topology_precedence_and_ambiguity(self):
        def roles(layer,names):
            return [f'blk.{layer}.{name}.weight' for name in names.split()]
        separate=roles(0,'attn_q attn_k attn_v attn_output')
        fused=roles(1,'attn_qkv attn_q_norm attn_k_norm attn_output')
        recurrent=roles(2,'attn_qkv attn_gate ssm_conv1d ssm_out')
        gated=roles(3,'attn_qkv_gate ssm_conv1d ssm_out')
        names=separate+fused+recurrent+gated+roles(4,'ffn_up')
        meta={'qwen35.block_count':5,'qwen35.nextn_predict_layers':1,
              'qwen35.attention.recurrent_layers':[0,0,1,1,0],'qwen35.full_attention_interval':1}
        self.assertEqual(generation.classify_blocks(meta,names),['full_attention']*2+['recurrent_ssm']*2)
        self.assertEqual(generation.classify_blocks({'qwen35.block_count':2,'qwen35.full_attention_interval':2},
                         roles(0,'attn_qkv attn_gate ssm_conv1d ssm_out')+fused),['recurrent_ssm','full_attention'])
        for bad in (names[1:],names+roles(1,'ssm_out'),names+roles(2,'attn_output'),roles(0,'attn_qkv')):
            with self.assertRaises(ValueError):generation.classify_blocks(meta,bad)
        for flags in ([0,0,1,1,1],[0,0],1):
            with self.assertRaises(ValueError):
                generation.classify_blocks({**meta,'qwen35.attention.recurrent_layers':flags},names)

    def test_guarded_runtime_identity_preserves_original_dictionary(self):
        from tools.sinq.optimizer.implementation import native_runtime_fingerprint
        from tools.sinq.optimizer.resources import file_digest
        class Inputs:
            fingerprint=staticmethod(file_digest)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);binary=root/'bin'/'bridge.exe';binary.parent.mkdir()
            binary.write_bytes(b'bounded executable fixture')
            (binary.parent/'ggml.dll').write_bytes(b'bounded runtime fixture')
            (root/'lib').mkdir();(root/'lib'/'libllama.so.1').write_bytes(b'bounded shared library')
            (root/'lib'/'unrelated.so').write_bytes(b'excluded library')
            self.assertEqual(generation._runtime_fingerprint(binary,Inputs()),native_runtime_fingerprint({'bridge':binary}))

    def test_indexed_queries_share_reader_and_preserve_legacy_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'imatrix.gguf';names=['first','second'];write_imatrix(path,names)
            reader=gguf.GGUFReader(path)
            try:
                tensors={t.name:t for t in reader.tensors}
                with patch.object(gguf,'GGUFReader',side_effect=AssertionError('indexed query reopened imatrix')):
                    for name in names:
                        np.testing.assert_array_equal(generation._importance(path,name,256,reader=reader,tensors=tensors),np.full(256,2,dtype='<f4'))
                with self.assertRaisesRegex(ValueError,'lacks selected tensor'):
                    generation._importance(path,'missing',256,reader=reader,tensors=tensors)
                np.testing.assert_array_equal(generation._importance(path,names[0],256),np.full(256,2,dtype='<f4'))
                self.assertFalse(reader.data._mmap.closed)
            finally:reader.data._mmap.close()


@unittest.skipUnless(os.environ.get('SINQ_NATIVE_BIN'),'local native binaries not configured')
class GenerationSessionTests(unittest.TestCase):
    def setUp(self):
        from sinq_test_fixture import native_fixture
        from importlib import import_module
        selector_config = import_module('test-sinq-optimizer-contract').config
        from tools.sinq.optimizer.baseline import resolve_stock
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d=Path(temp.name)
        self.output=self.d/'bank'
        source=self.d/'source.gguf'
        native_fixture(source)
        self.names=['blk.0.ffn_up.weight','blk.1.attn_output.weight']
        self.imatrix=self.d/'imatrix.gguf'
        write_imatrix(self.imatrix,self.names)
        types=self.d/'allocation.txt'
        types.write_text(r'^blk\.0\.ffn_up\.weight$=q5_0'+'\n'+r'^blk\.1\.attn_output\.weight$=q4_k'+'\n.*=f32')
        binaries=Path(os.environ['SINQ_NATIVE_BIN'])
        suffix='.exe' if os.name=='nt' else ''
        self.config=dict(selector_config(),source=str(source),bin_dir=str(binaries),
                         native_bridge=str(binaries/('llama-sinq-native'+suffix)),
                         allocation=dict(types=str(types)),imatrix=str(self.imatrix),output_directory=str(self.output))
        self.config['stock_baseline_manifest']=str(resolve_stock(self.config,self.d/'stock'))
        self.proposals=[{name:dict(generator='sinq',strip_width=32,iterations=4,strength=s)
                        for name in self.names} for s in (.5,.75)]

    def test_incremental_resume_and_batching(self):
        real=generation.native_codec.request
        with patch.object(generation.native_codec,'request',wraps=real) as calls:
            first=generation.generate(self.config,self.proposals)
            self.assertEqual(calls.call_count,4)
            self.assertEqual(len(calls.call_args.args[1]['candidates']),2)
            calls.reset_mock()
            repeated=generation.generate(self.config,self.proposals,resume=self.output)
            calls.assert_not_called()
            self.assertEqual(first,repeated)
            self.proposals[0][self.names[0]]['strength']=.4
            extended=generation.generate(self.config,self.proposals,resume=self.output)
            self.assertEqual(calls.call_count,1)
        self.assertEqual(extended['assignments'][1],first['assignments'][1])
        self.assertNotEqual(extended['registry_sha256'],first['registry_sha256'])
        self.assertEqual(first['inventory'][self.names[0]]['shape'],[512,256])
        self.assertEqual(first['inventory'][self.names[0]]['actual_bpw'],5.5)
        self.assertEqual(first['inventory'][self.names[1]]['qtype'],'Q4_K')
        self.assertEqual(first['inventory'][self.names[0]]['block_kind'],'recurrent_ssm')
        self.assertEqual(first['inventory'][self.names[1]]['block_kind'],'full_attention')

        from tools.sinq.optimizer.assembly import assemble_config
        from tools.sinq.optimizer.run_state import checkpoint,load_checkpoint
        from tools.sinq.optimizer.resources import atomic_write,canonical_json
        identity=dict(checksum='a'*64,generation_identity_sha256=first['generation_identity_sha256'])
        from tools.sinq.optimizer.selector import SCREEN
        ledger = [dict(label='stock',ctx_limit=0),dict(label='G1',ctx_limit=0)]
        ledger.extend(dict(label=name,ctx_limit=SCREEN) for name in ('G1','G2','depth_AB'))
        saved=checkpoint(identity,'8',1,first,dict(ledger=ledger))
        path=self.d/'progress.json'
        atomic_write(path,canonical_json(saved),max_bytes=4096)
        self.assertEqual(load_checkpoint(path,identity,first,'26'),saved)
        with self.assertRaises(ValueError):load_checkpoint(path,identity,extended,'8')
        self.assertEqual(load_checkpoint(path,identity,first,'3'),saved)
        with self.assertRaisesRegex(ValueError,'^budget smaller than committed progress$'):
            load_checkpoint(path,identity,first,'2')
        config=dict(candidate_manifest=self.output/('snapshot-'+first['checksum']+'.json'),
                    source_gguf=self.config['source'],assignment=first['assignments'][0],
                    native_loader=Path(self.config['bin_dir'])/('llama-sinq-model.exe' if os.name=='nt' else 'llama-sinq-model'),
                    output_gguf=self.d/'assembled.gguf',threads=2,budgets=self.config['limits'])
        self.assertEqual(assemble_config(config)['status'],'PASS')

    def test_descriptor_recovery_before_completion(self):
        real=generation.native_codec.request
        with patch.object(generation_state.Registry,'publish',side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):generation.generate(self.config,self.proposals)
        self.assertFalse(list(self.output.glob('snapshot-*')))
        with patch.object(generation.native_codec,'request',wraps=real) as calls:
            generation.generate(self.config,self.proposals,resume=self.output)
            self.assertEqual(calls.call_count,3)

    def test_incomplete_maps_and_corruption(self):
        with self.assertRaises(ValueError):generation.generate(self.config,[{}])
        generation.generate(self.config,self.proposals)
        batch=next(self.output.glob('batch-*.json'))
        batch.rename(self.d/'removed-batch.json')
        with self.assertRaisesRegex(ValueError,'missing completion'):
            generation.generate(self.config,self.proposals,resume=self.output)
        batch.write_text('{}')
        with self.assertRaises(ValueError):generation.generate(self.config,self.proposals,resume=self.output)

    def test_source_hashes_bounded_per_invocation_and_one_imatrix_reader(self):
        source=Path(self.config['source']).resolve();real_hash=prepared.file_digest;real_reader=gguf.GGUFReader
        hashes=[];readers=[]
        def hashed(path):
            if Path(path).resolve()==source:hashes.append(source)
            return real_hash(path)
        def opened(path,*args,**kwargs):
            if Path(path).resolve()==self.imatrix.resolve():readers.append(path)
            return real_reader(path,*args,**kwargs)
        for resume in (None,self.output):
            hashes.clear();readers.clear()
            with patch.object(prepared,'file_digest',side_effect=hashed),patch.object(gguf,'GGUFReader',side_effect=opened):
                run=generation.generate(self.config,self.proposals,resume=resume)
            self.assertEqual(len(run['tensors']),2)
            self.assertEqual(len(readers),1)
            if os.name=='nt':self.assertEqual(len(hashes),1)
            else:self.assertEqual(len(hashes),0)  # Linux retains original full-file checks.

    @unittest.skipUnless(os.name=='nt','mandatory Windows guard integration')
    def test_source_write_denied_during_tensor_generation(self):
        real=generation.native_codec.request;attempts=[]
        def request(binary,value,directory,**kwargs):
            if value['operation']=='generate':
                with self.assertRaises(OSError):
                    with Path(self.config['source']).open('r+b') as stream:stream.write(b'bad')
                attempts.append(True)
            return real(binary,value,directory,**kwargs)
        with patch.object(generation.native_codec,'request',side_effect=request):generation.generate(self.config,self.proposals)
        self.assertEqual(len(attempts),2)

    @unittest.skipUnless(os.name=='nt','Windows unsupported-guard fallback')
    def test_unsupported_guard_uses_full_hashes_and_detects_mutation(self):
        real=generation.file_digest;hashes=[]
        def hashed(path):
            if Path(path).resolve()==Path(self.config['source']).resolve():hashes.append(path)
            return real(path)
        with patch.object(prepared,'GuardedFile',side_effect=OSError('unsupported volume')),patch.object(generation,'file_digest',side_effect=hashed):
            generation.generate(self.config,self.proposals)
        self.assertGreaterEqual(len(hashes),3)
        # No cached digest from the successful invocation survives into resume.
        source=Path(self.config['source'])
        with source.open('r+b') as stream:
            stream.seek(-1,2);last=stream.read(1);stream.seek(-1,2);stream.write(bytes([last[0]^1]))
        with patch.object(prepared,'GuardedFile',side_effect=OSError('unsupported volume')):
            with self.assertRaisesRegex(ValueError,'identity'):generation.generate(self.config,self.proposals,resume=self.output)

    def test_active_session_integrity_failure_is_not_a_fallback(self):
        with patch.object(generation_state,'_run_generation',side_effect=RuntimeError('guarded file identity changed')):
            with self.assertRaisesRegex(RuntimeError,'identity changed'):generation.generate(self.config,self.proposals)
        self.assertFalse(self.output.exists())


if __name__=='__main__':unittest.main()
