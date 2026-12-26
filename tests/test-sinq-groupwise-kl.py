import sys, tempfile, unittest, math, os, subprocess, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer.selector import State
from tools.sinq.optimizer.kl import full_vocabulary_kl, validate_split, NativeKLEvaluator
import gguf

from sinq_test_fixture import native_fixture

class SelectionTest(unittest.TestCase):
    def test_kl_direction_and_alignment(self):
        p=np.log([[0.75,0.25]]); q=np.log([[0.5,0.5]])
        self.assertAlmostEqual(full_vocabulary_kl(p,q,[1],[1]),.75*math.log(1.5)+.25*math.log(.5))
        with self.assertRaises(ValueError): full_vocabulary_kl(p,q,[1],[0])
        with self.assertRaises(ValueError): validate_split('final-test')
    @unittest.skipUnless(os.environ.get('SINQ_NATIVE_BIN'),'set SINQ_NATIVE_BIN for actual native CPU KL/assembly smoke')
    def test_native_cpu_kl_and_hybrid(self):
        from tools.sinq.optimizer.cache import CandidateStore
        from tools.sinq.optimizer.assembly import assemble
        from tools.sinq.optimizer.resources import file_digest
        binaries=Path(os.environ['SINQ_NATIVE_BIN']); suffix='.exe' if os.name=='nt' else ''
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/'source.gguf'; native_fixture(source)
            for count in (24,32):
                forward=subprocess.run([str(binaries/('llama-sinq-model'+suffix)),'--forward',str(source),*map(str,[1]+[3]*(count-1))],capture_output=True,timeout=120,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
                self.assertEqual(forward.returncode,0,forward.stderr.decode(errors='replace')[-1500:])
                self.assertTrue(np.isfinite(json.loads(forward.stdout)['logits']).all())
            rejected=subprocess.run([str(binaries/('llama-sinq-model'+suffix)),'--forward',str(source),*map(str,[1]+[3]*32)],capture_output=True,timeout=120,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
            self.assertEqual(rejected.returncode,1)
            self.assertIn(b'forward token budget',rejected.stderr)
            corpus=d/'tokens.txt'; corpus.write_text('abcdefg',encoding='utf-8')
            evaluator=NativeKLEvaluator(binaries/('llama-perplexity'+suffix),context=32,batch=24,microbatch=24,max_tokens=32)
            ref=d/'reference.bin'; manifest=evaluator.create_reference(source,corpus,ref,expected_tokens=[1,3,4,5,6,7,8,9])
            self.assertEqual(manifest['alignment']['vocabulary'],32)
            identity_score=evaluator.evaluate(source,corpus,ref,cache_directory=d/'kl-cache')
            # The established native reference format is compressed, not exact FP64 logits.
            self.assertLess(identity_score,1e-4)
            name='blk.0.ffn_up.weight'; selected=d/'selected.txt'; selected.write_text(name+'\n')
            quantized=d/'quantized.gguf'
            config=d/'direct.json';config.write_text(json.dumps(dict(schema_version=2,defaults=dict(generator='sinq',strip_width=64,iterations=16,strength=1.0),targets=dict(include=[name]))))
            args=[str(binaries/('llama-quantize'+suffix)),'--pure','--sinq-config',str(config),str(source),str(quantized),'Q5_0','32']
            result=subprocess.run(args,env=dict(os.environ,OMP_NUM_THREADS='32',MKL_NUM_THREADS='32',CUDA_VISIBLE_DEVICES=''),capture_output=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace')[-1500:])
            r=gguf.GGUFReader(quantized); original=gguf.GGUFReader(source)
            tensor=next(t for t in r.tensors if t.name==name); scale=next(t for t in r.tensors if t.name==name+'.sinq_scale2')
            h=file_digest(source)
            p=dict(source_sha256=h,tensor_name=name,shape=[512,256],source_qtype='F32',qtype='Q5_0',input_sha256=hashlib.sha256(next(t for t in original.tensors if t.name==name).data.tobytes()).hexdigest(),recipe_sha256=h,imatrix_sha256=None,codec={'implementation':'ggml','chunk_rows':64,'rows_per_expert':512},sinq={'strip_width':64,'iterations':16,'strength':1.0,'algorithm':'sinkhorn_log','numerics':'serialized-f16-diagonal'},generator={'generator':'sinq','strip_width':64,'iterations':16,'strength':1.0},producer={'runtime_sha256':h,'source_sha256':h,'binary_sha256':file_digest(binaries/('llama-quantize'+suffix))})
            store=CandidateStore(d/'cache'); key=store.put(p,tensor.data.tobytes(),scale.data.tobytes())
            r.data._mmap.close(); original.data._mmap.close()
            output=d/'hybrid.gguf'
            assemble(source,output,store,{name:key},native_validate=lambda path:evaluator.evaluate(path,corpus,ref))
            score=evaluator.evaluate(output,corpus,ref,cache_directory=d/'kl-cache')
            self.assertTrue(math.isfinite(score)); self.assertGreaterEqual(score,0)
            self.assertEqual(score,evaluator.evaluate(output,corpus,ref,cache_directory=d/'kl-cache'))

    def test_state_identity(self):
        a=State.create(dict(x='a',y='b'),{'recipe':1})
        self.assertEqual(a.state_id,State.create(dict(y='b',x='a'),{'recipe':1}).state_id)
        self.assertNotEqual(a.state_id,State.create(dict(a.assignment),{'recipe':2}).state_id)

if __name__=='__main__': unittest.main()
