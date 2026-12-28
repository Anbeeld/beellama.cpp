"""Scripted ordering, deadline and recovery regressions."""
from pathlib import Path
import sys
import unittest
import tempfile
import time
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer.selector import ladder, priors, beats, SCREEN
from tools.sinq.optimizer.selection import Budget, Run, safety, teacher_tokens
from tools.sinq.optimizer.kl import reference_bytes


class ColdAdmissionTests(unittest.TestCase):
    def test_existing_teacher_admission(self):
        from tools.sinq.optimizer import selection
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.gguf'
            teacher = root/'control'/'teacher.bin'
            sidecar = teacher.with_suffix('.bin.json')
            sidecar.parent.mkdir()
            sidecar.touch()
            config = dict(source=str(source),selection='unused',bin_dir=tmp,
                          execution=dict(threads=4,context=65536,devices=[]),
                          limits=dict(timeout_seconds=1800,max_output_bytes=10**10))
            manifest = dict(schema_version=2,alignment=dict(tokens=range(297194)))
            stat = Path.stat
            def sizes(path,*args,**kwargs):
                if path in (source,teacher):
                    return Mock(st_size=8670000000 if path==source else 147601497864)
                return stat(path,*args,**kwargs)
            for supplied in (False,True):
                if supplied:
                    config['reference'] = dict(file=str(teacher),manifest=str(sidecar))
                run = Run(config,root,'15m',time.monotonic_ns())
                with patch.object(Path,'stat',sizes), patch.object(selection,'read_json',return_value=manifest), \
                     patch.object(selection,'_kl_evaluator',side_effect=InterruptedError) as oracle, \
                     patch.object(selection,'teacher_tokens',side_effect=AssertionError):
                    with self.assertRaises(InterruptedError):
                        run.control()
                    self.assertEqual(oracle.call_args.kwargs['max_tokens'],297194)
                    self.assertEqual(oracle.call_args.kwargs['reference']['file'],str(teacher))

    def test_production_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root/'selection.txt'
            data = b'word '*260000
            corpus.write_bytes(data+b'\n')
            config = dict(selection=str(corpus),bin_dir=tmp,source='source.gguf',
                          execution=dict(threads=4,context=65536),
                          limits=dict(timeout_seconds=1800,max_output_bytes=147601497864))
            run = Run(config,root,'2h',time.monotonic_ns())
            run.devices = [0,1]
            self.assertEqual(teacher_tokens(config,run.timer,248320),297194)
            binary = root/('llama-tokenize.exe' if sys.platform=='win32' else 'llama-tokenize')
            binary.touch()
            with patch('subprocess.run',return_value=Mock(stdout=b'Total number of tokens: 297194\r\n')) as tokenize:
                tokens = teacher_tokens(config,run.timer,248320)
                self.assertEqual(tokenize.call_args.kwargs['input'],data)
                self.assertEqual(tokenize.call_args.args[0][3:],
                                 ['--no-escape','--no-parse-special','--stdin','--ids','--show-count'])
            size = reference_bytes(tokens,248320)
            self.assertEqual(size,147601497864)
            run.admit_control(8670000000,size,True)
            for budget in ('15m','30m','1h','2h','10s'):
                run.timer = Budget(budget,time.monotonic_ns(),1800)
                if budget=='10s':
                    with self.assertRaises(TimeoutError):
                        run.admit_control(8670000000,size,False)
                else:
                    run.admit_control(8670000000,size,False)
                    self.assertTrue(run.timer.admit('G1',1,1))


class LadderTests(unittest.TestCase):
    def setUp(self):
        self.inventory = {f'{i}.{role}':dict(layer=i,mutable=True,shape=[2,256],qtype='Q4_K',
                          block_kind='full_attention' if i%2 else 'recurrent_ssm')
                          for i in range(16) for role in ('ffn','attn')}
        self.generated,self.trials,self.cache = [],[],{}
        self.waves = []

    def timed_run(self,budget):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = dict(bin_dir=tmp.name,execution=dict(threads=4,context=65536),
                      limits=dict(timeout_seconds=3600,max_output_bytes=10**10))
        run = Run(config,Path(tmp.name),budget,0)
        now = 0
        def spend(seconds):
            nonlocal now
            now += seconds*10**9

        run.timer.clock = lambda: now
        run.devices = [0,1]
        run.inventory = self.inventory
        run.run = dict(checksum='run')
        run.lock = dict(baseline_sha256='stock')
        run.stock = run.root/'stock.gguf'
        def control():
            run.admit_control(8670000000,147601497864,False)
            spend(300)

        def canonical(model,state_id,limit):
            self.assertEqual((model,state_id,limit),(run.stock,'stock',0))
            spend(300)
            return dict(ctx_limit=0,score=1.,wall_seconds=280)

        def generate(label,spec):
            with run.timer.measure('generate'):
                spend(70)
            return {n:label for n in spec}

        def evaluate(batch,limit):
            if not limit:
                self.assertTrue(run.timer.fits(0,len(batch)))
            for trial in batch:
                with run.timer.measure('screen' if limit else 'full'):
                    spend(50 if limit else 290)
            return [1.]*len(batch)

        def publish(winner,report):
            spend(490)
            self.assertLess(now,run.timer.deadline)
            return report

        run.control,run.canonical,run.generate = control,canonical,generate
        run.evaluate,run.publish = evaluate,publish
        run.qualify,run.verify_device,run.checkpoint = Mock(),Mock(),Mock()
        run.key = lambda state,limit: (state,limit)
        return run

    def test_stock_calibrates_confirmation_and_publication(self):
        for budget,slots in [('30m',1),('1h',4)]:
            with self.subTest(budget=budget):
                run = self.timed_run(budget)
                report = run.execute()
                self.assertEqual(run.timer.bounds['full'],375)
                self.assertEqual(run.timer.upper('full'),362.5)
                self.assertGreaterEqual(run.timer.upper('publish'),490)
                self.assertEqual(report['stop_reason'],'deadline reserve')
                self.assertEqual(report['reserved_slots'],slots)
                self.assertEqual(len(report['confirmations']),min(3,slots))

    def test_control_leaves_no_donor_budget(self):
        run = self.timed_run('15m')
        with self.assertRaisesRegex(TimeoutError,
                '^insufficient budget for control, one donor, confirmation and publication$'):
            run.execute()
        self.assertEqual(run.timer.clock(),600*10**9)

    def test_restored_native_stock_timing_caps_slots(self):
        run = self.timed_run('30m')
        run.control()
        run.timer.slots = 4
        run.timer.calibrate(dict(wall_seconds=300))
        self.assertEqual(run.timer.capacity(),2)
        self.assertEqual(run.timer.upper('full'),375)
        self.assertGreaterEqual(run.timer.upper('publish'),490)

    def search(self,tier,scores=None,full=None,interrupt=None,admit=lambda *_:True):
        def generate(label,spec):
            self.generated.append(label)
            return {n:label for n in spec}

        def evaluate(batch,limit):
            if limit and batch[0].label.startswith('G'):
                self.waves.append([t.label for t in batch])
            values = []
            for t in batch:
                key = t.state.state_id,limit
                if key not in self.cache:
                    if interrupt==t.label:
                        raise InterruptedError
                    self.trials.append((limit,t))
                    table = scores if limit else full
                    self.cache[key] = (table or {}).get(t.label,1.)
                values.append(self.cache[key])
            return values
        confirmed = {key:score for (key,limit),score in self.cache.items() if limit==0}
        return ladder(self.inventory,'run',tier,generate,evaluate,admit,
                      lambda:2 if tier=='quick' else 4,confirmed)

    def test_tiers_order_masks_and_ties(self):
        for tier,count,screens in [('quick',2,2),('standard',4,8),('thorough',6,26)]:
            self.setUp()
            winner,report = self.search(tier,{'G3':.8,'depth_AB':.7,'band_7_G1':.6})
            self.assertEqual(self.generated,[f'G{i+1}' for i in range(count)])
            self.assertEqual(winner.label,'G1')
            trials = [x for n,x in self.trials if n==SCREEN]
            self.assertEqual(len(trials),screens)
            self.assertEqual(len(report['confirmations']),2 if tier=='quick' else 4)
            if count>2:
                self.assertEqual([t.label for t in trials[2:6]],['depth_AB','depth_BA','type_AB','type_BA'])
                for t in trials[2:6]:
                    for name,value in t.state.assignment:
                        i = self.inventory[name]['layer']
                        mask = i<8 if t.label.startswith('depth') else i%2==1
                        self.assertEqual(value,'G1' if mask==t.label.endswith('AB') else 'G2')
            if count==6:
                self.assertEqual(self.waves,[['G1','G2'],['G3','G4'],['G5','G6']])
                self.assertEqual([i for b in report['bands'] for i in range(b['start'],b['end'])],list(range(16)))
                self.assertTrue(all(b['parent']=='G3' for b in report['bands']))

    def test_iq3_xxs_warm_mixed_finalist_replacement(self):
        for detail in self.inventory.values():
            detail.update(qtype='IQ3_XXS')
        scores = {'G1':.15,'G2':.17,'G4':.16,'depth_AB':.14,'band_3_G4':.13}
        full = {'G1':.15004839,'depth_AB':.14982311,'band_3_G4':.151}
        quick,_ = self.search('quick',scores,full)
        standard,_ = self.search('standard',scores,full)
        self.assertEqual((quick.label,standard.label),('G1','depth_AB'))
        before = len(self.trials)
        thorough,report = self.search('thorough',scores,full)
        self.assertEqual([t.label for limit,t in self.trials[before:] if not limit],['band_3_G4'])
        self.assertEqual(thorough,standard)
        self.assertEqual(report['confirmations'][0],dict(label='depth_AB',score=full['depth_AB'],
                                                       state_id=standard.state.state_id))
        self.assertLessEqual(full[thorough.label],full[standard.label])
        self.assertLessEqual(full[standard.label],full[quick.label])

    def test_new_global_narrows_confirmed_mix_margin(self):
        scores = {'depth_AB':.7,'band_0_G2':.65,'G5':.8}
        full = {'depth_AB':.998,'G5':.9985}
        standard,_ = self.search('standard',scores,full)
        thorough,report = self.search('thorough',scores,full)
        self.assertEqual(report['confirmations'][1]['label'],'G5')
        self.assertEqual(standard.label,'depth_AB')
        self.assertEqual(thorough,standard)

    def test_single_donor_reserve(self):
        budget = Budget('55s',0,10,lambda:0)
        budget.bounds = dict(generate=10,screen=10,full=10,publish=10)
        self.assertFalse(budget.admit('G2',1,2))
        winner,report = self.search('quick',admit=budget.admit)
        self.assertEqual((winner.label,report['stop_reason']),('G1','deadline reserve'))
        self.assertEqual(self.generated,['G1'])
        self.assertEqual(self.waves,[['G1']])
        self.assertTrue(budget.admit('G2',1,2,generated=1))

    def test_duplicate_global_ordinals(self):
        maps,_ = priors(self.inventory)
        maps[1] = maps[0]
        maps[2] = maps[0]
        with patch('tools.sinq.optimizer.selector.priors',return_value=(maps,[])):
            _,report = self.search('standard')
        self.assertEqual(self.waves,[['G1'],['G4']])
        self.assertEqual([t.ordinal for n,t in self.trials if n],[1,4])
        self.assertEqual([s['duplicate'] for s in report['skipped'] if 'duplicate' in s],['G1','G1'])

    def test_interrupted_global_replay(self):
        with self.assertRaises(InterruptedError):
            self.search('quick',interrupt='G2')
        resumed = self.search('quick')
        ordered = self.trials
        self.setUp()
        self.assertEqual(self.search('quick'),resumed)
        self.assertEqual(ordered,self.trials)

    def test_plateau_and_reversal(self):
        _,report = self.search('thorough')
        self.assertEqual(report['stop_reason'],'plateau')
        self.assertEqual(len(self.generated),4)
        self.setUp()
        winner,r = self.search('thorough',{'depth_AB':.7,'G3':.6,'band_0_G1':.5,'G6':.4},{'G6':.3})
        self.assertEqual(r['bands'][1]['parent'],'band_0_G1')
        self.assertEqual(r['confirmations'][0]['label'],'G6')
        self.assertEqual(winner.label,'G6')
        self.setUp()
        winner,_ = self.search('standard',{'depth_AB':.7},{'G2':.6,'depth_AB':.65})
        self.assertEqual(winner.label,'G2')
        self.setUp()
        winner,_ = self.search('standard',{'depth_AB':.7},{'G2':.6,'depth_AB':.59})
        self.assertEqual(winner.label,'depth_AB')
        self.assertFalse(beats(.999,1.))
        self.assertFalse(beats(1e-7,2e-7))

    def test_interrupted_band_replay(self):
        scores = {'G3':.8,'band_0_G1':.4,'band_0_G2':.5}
        with self.assertRaises(InterruptedError):
            self.search('thorough',scores,interrupt='band_1_G2')
        resumed = self.search('thorough',scores)
        ordered = self.trials
        self.setUp()
        self.assertEqual(self.search('thorough',scores),resumed)
        self.assertEqual(ordered,self.trials)
        alternatives = [dict(t.state.assignment) for n,t in ordered if n and t.label.startswith('band_0')]
        self.assertEqual(len(alternatives),2)
        self.assertEqual({a['0.ffn'] for a in alternatives},{'G1','G2'})

    def test_physical_rows_and_substitution(self):
        self.inventory['0.ffn'].update(qtype='Q2_K')
        self.inventory['0.attn'].update(shape=[2,48])
        maps,changed = priors(self.inventory)
        self.assertEqual(maps[0]['0.ffn']['strip_width'],32)
        self.assertEqual(maps[0]['0.attn']['strip_width'],16)
        self.assertTrue(changed)
        for d in self.inventory.values():
            d.update(qtype='IQ1_M')
        with self.assertRaises(ValueError):
            priors(self.inventory)

    def test_deadline_reserve(self):
        now = [0]
        b = Budget('100s',0,10,lambda:now[0])
        b.bounds = dict(generate=10,screen=10,full=10,publish=10)
        self.assertTrue(b.admit('G1',1,1))
        self.assertEqual(b.slots,1)
        self.assertTrue(b.admit('G2',1,1))
        self.assertEqual(b.slots,2)
        now[0] = 41*10**9
        self.assertFalse(b.admit('depth_AB',2,1))
        self.assertEqual(b.slots,3)
        now[0] = 100*10**9
        self.assertFalse(b.admit('G3',3,1))
        b.history = [dict(kind='screen',seconds=x) for x in [100]+list(range(8))]
        self.assertEqual(b.upper('screen'),8.75)

    def test_safety(self):
        self.assertIsNone(safety(.1,.2)['warning'])
        self.assertIn('+0',safety(.2,.2)['warning'])
        self.assertEqual(safety(.3,.2)['delta'],.3-.2)


if __name__=='__main__':
    unittest.main()
