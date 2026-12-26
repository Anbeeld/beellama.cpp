"""Scripted ordering, deadline and recovery regressions."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'gguf-py')]
from tools.sinq.optimizer.selector import ladder, priors, beats, SCREEN
from tools.sinq.optimizer.selection import Budget, safety


class LadderTests(unittest.TestCase):
    def setUp(self):
        self.inventory = {f'{i}.{role}':dict(layer=i,mutable=True,shape=[2,256],qtype='Q4_K',
                          block_kind='full_attention' if i%2 else 'recurrent_ssm')
                          for i in range(16) for role in ('ffn','attn')}
        self.generated,self.trials,self.cache = [],[],{}

    def search(self,tier,scores=None,full=None,interrupt=None):
        def generate(label,spec):
            self.generated.append(label)
            return {n:label for n in spec}

        def evaluate(batch,limit):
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
        return ladder(self.inventory,'run',tier,generate,evaluate,lambda *_:True,
                      lambda:2 if tier=='quick' else 4)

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
                self.assertEqual([i for b in report['bands'] for i in range(b['start'],b['end'])],list(range(16)))
                self.assertTrue(all(b['parent']=='G3' for b in report['bands']))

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
