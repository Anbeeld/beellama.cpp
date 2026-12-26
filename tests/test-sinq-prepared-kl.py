"""Prepared native output boundary; real-model numerical parity is separate."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer.prepared_kl import PreparedEvaluatorPool, wire, attest, PreparedGroupwiseEvaluator, validate_reference_evidence

from tools.sinq.optimizer.kl import score_rows


def token_metrics(path,tokens,context):
    return score_rows(path,dict(tokens=tokens,context=context,vocabulary=8))['score']


class PreparedKLTests(unittest.TestCase):
    def output(self,root,rows):
        path=root/'tokens.tsv'
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream,delimiter='\t')
            writer.writerow(['input_index','context_position','target_token','kld','base_nll','candidate_nll','top1_agree','candidate_top1'])
            writer.writerows(rows)
        return path

    def test_aligned_finite_metrics_and_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.output(Path(tmp),[[0,0,2,.1,3,4,1,2],[1,1,3,.3,5,6,0,2]])
            score=token_metrics(p,[1,2,3],8)
            self.assertEqual(score,.2)
            self.assertEqual(score_rows(p,dict(tokens=[1,2,3],context=8,vocabulary=8))['scored_predictions'],2)

    def test_alignment_count_nonfinite_and_invalid_probability_rejected(self):
        valid=[0,0,2,.1,3,4,1,2]
        with tempfile.TemporaryDirectory() as tmp:
            for column,value in [(0,1),(1,1),(2,3),(3,'nan'),(3,-.1),(4,'inf'),(5,'nan'),(6,.5)]:
                row=list(valid);row[column]=value
                with self.subTest(column=column,value=value),self.assertRaises(ValueError):
                    token_metrics(self.output(Path(tmp),[row]),[1,2],8)
            with self.assertRaises(ValueError):token_metrics(self.output(Path(tmp),[]),[1,2],8)
            with self.assertRaises(ValueError):token_metrics(self.output(Path(tmp),[valid,valid]),[1,2],8)

    def test_reference_origin_and_model_semantics_fail_closed(self):
        import copy
        gpu={'uuid':'GPU-origin','pci_bus_id':'0000:01:00.0'}
        policy={'gpu':gpu};header={'context':4,'vocabulary':8,'tokens':[1,2,3]}
        manifest={'schema_version':2,'policy':policy,'alignment':header,'source_sha256':'source',
            'tokenizer':'graph-and-tokenizer','execution_evidence':{'gpu':gpu,'offloaded_layers':7,'total_layers':7}}
        kwargs={'policy':policy,'header':header,'source_sha256':'source','tokenizer':'graph-and-tokenizer'}
        validate_reference_evidence(manifest,**kwargs)
        for field,value in [('schema_version',1),('source_sha256','wrong-source'),('tokenizer','wrong-tokenizer'),('alignment',{}),('policy',{})]:
            bad=copy.deepcopy(manifest);bad[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):validate_reference_evidence(bad,**kwargs)
        for field,value in [('gpu',{'uuid':'GPU-wrong'}),('offloaded_layers',0),('offloaded_layers',32),('total_layers',32)]:
            bad=copy.deepcopy(manifest);bad['execution_evidence'][field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):validate_reference_evidence(bad,**kwargs)

    def test_no_silent_cpu_fallback(self):
        class Oracle:gpu=None
        with self.assertRaisesRegex(ValueError,'CUDA'):
            PreparedGroupwiseEvaluator(Oracle(),'unused','unused','unused',native_loader='unused')

    def test_wire_and_attestation(self):
        with self.assertRaises(ValueError):
            wire(dict(value='a'*(1<<20)))
        gpu = {'pci_bus_id':'0000:01:00.0'}
        log = 'using device CUDA0 (GPU) (0000:01:00.0)\noffloaded 3/3 layers to GPU'
        attest(log,gpu,3)
        for bad in ('3/4','0/0','2/2','3/0'):
            with self.assertRaises(RuntimeError):
                attest(log.replace('3/3',bad),gpu,3)
        with self.assertRaises(RuntimeError):
            attest(log.replace('01:00','02:00'),gpu,3)

    def test_malformed_score_never_commits(self):
        from unittest.mock import Mock
        from tools.sinq.optimizer.prepared_kl import PreparedGroupwiseEvaluator
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker = object.__new__(PreparedGroupwiseEvaluator)
            worker.header = dict(tokens=[1,2],context=8,vocabulary=8)
            worker.active = {'tensor':'original'}
            worker._send = Mock()
            msg = dict(request_id='id',ctx_limit=8,updates=[],token_output=str(root/'tokens.tsv'))
            result = dict(status='PASS',request_id='id',ctx_limit=8,scored_predictions=1)
            for change in (dict(status='FAIL'),dict(request_id='old'),dict(ctx_limit=0),
                           dict(scored_predictions=None),{}):
                worker._receive = Mock(return_value=dict(result,**change))
                with self.assertRaises((RuntimeError,FileNotFoundError)):
                    worker.score((msg,{'tensor':'new'}))
                self.assertEqual(worker.active,{'tensor':'original'})
            self.output(root,[[0,0,2,.1,3,4,1,2]])
            worker._receive = Mock(return_value=dict(result,scored_predictions=2))
            with self.assertRaisesRegex(RuntimeError,'count'):
                worker.score((msg,{'tensor':'new'}))
            self.assertEqual(worker.active,{'tensor':'original'})

    def test_order_retry_and_reap(self):
        import threading
        from types import SimpleNamespace
        event = threading.Event()
        started,closed = [],[]
        class Worker:
            def __init__(self,i):
                self.i = i
                started.append(i)
            def request(self,state,n):
                return state.state_id
            def score(self,key):
                if self.i==1:
                    event.set()
                elif key=='a':
                    if started.count(0)==1:
                        raise TimeoutError('timeout')
                    if not event.wait(5):
                        raise AssertionError
                return dict(score=1,rows_sha256=key)
            def close(self):
                closed.append(self.i)
        pool = PreparedEvaluatorPool(2,Worker)
        states = [SimpleNamespace(state_id=k) for k in 'ab']
        rows = list(pool.evaluate(states,8192))
        self.assertEqual([r['rows_sha256'] for r in rows],list('ab'))
        self.assertEqual(started,[0,1,0])
        pool.close()
        self.assertCountEqual(started,closed)


def physical(binaries):
    import os
    import threading
    import time
    from contextlib import ExitStack
    from importlib import import_module
    from tools.sinq.optimizer.selection import Run
    from tools.sinq.optimizer.selector import State, priors
    from tools.sinq.optimizer.schemas import load_config
    from tools.sinq.optimizer.run_state import selection_lock

    fixture = import_module('test-sinq-optimizer-e2e').fixture
    parent = os.environ.get('CUDA_VISIBLE_DEVICES')
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        d = Path(tmp)
        config = load_config(fixture(d,binaries,True))
        root = d/'run'
        root.mkdir()
        stack.enter_context(selection_lock(root))
        run = Run(config,root,'standard',time.monotonic_ns())
        run.control()
        run.work = root/'physical'
        run.work.mkdir()
        maps,_ = priors(run.inventory)
        states = [State.create(run.generate(f'G{i+1}',spec),'test') for i,spec in enumerate(maps[:2])]
        run.store = stack.enter_context(run.cache())
        run.qualify(stack)
        pool = run.pool
        assert pool is not None,run.errors
        workers = [pool._worker(i) for i in range(2)]
        processes = [w.proc for w in workers]
        assert len({w.output for w in workers})==len({w.oracle.gpu['uuid'] for w in workers})==2
        for w in workers:
            env = w.oracle._environment()
            assert env['CUDA_VISIBLE_DEVICES']==w.oracle.gpu['uuid']
            assert env['OMP_NUM_THREADS']==env['MKL_NUM_THREADS']=='4'
            assert w.total==3 and w.command[w.command.index('--device')+1]=='CUDA0'
            print('attested CUDA0',w.oracle.gpu,w.total,'/',w.total,flush=True)
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==parent
        done = threading.Event()
        first,second = [w.score for w in workers]
        def delayed(request):
            if not done.wait(60):
                raise TimeoutError
            return first(request)
        def signal(request):
            result = second(request)
            done.set()
            return result
        workers[0].score,workers[1].score = delayed,signal
        parallel = list(pool.evaluate(states,8))
        workers[0].score,workers[1].score = first,second
        assert pool.completions[:2]==[s.state_id for s in states[::-1]]
        assert parallel[1]['peer']['gpu']==run.devices[1]
        assert not pool.failures
        origin = workers[0]
        full = list(pool.evaluate(states[:1],0))[0]
        assert full['scored_predictions']==42
        serial = [list(pool.evaluate([s],8))[0] for s in states]
        assert processes[0] is origin.proc
        def ordered(rows):
            return [(r['score'],r['rows_sha256'],r['scored_predictions']) for r in rows]
        assert ordered(serial)==ordered(parallel)
        print('N=8 -> 0 -> 8, reversed completion, ordered one and two GPU scores',ordered(serial),ordered(parallel))
        stock = State.create({k:v['stock'] for k,v in run.snapshot['tensors'].items()},'stock')
        for w in workers:
            w.evaluate(stock,0)
            assert w.active==dict(stock.assignment)
        assert workers[0].last_execution['rows_sha256']==workers[1].last_execution['rows_sha256']
        pool.close()
        assert all(p.poll()==0 for p in processes)
        assert all(not w.reader.is_alive() for w in workers)
        model = d/'canonical.gguf'
        run.assemble(model,dict(states[0].assignment),run.store)
        oracle = run.canonical(model,states[0].state_id,0)
        assert ordered([oracle])==ordered([full])
        print('PASS reaped',[(p.pid,p.returncode) for p in processes],'before canonical parity',ordered([oracle]))


if __name__=='__main__':
    if sys.argv[1:2]==['--physical']:
        physical(Path(sys.argv[2]).resolve())
    else:
        unittest.main()
