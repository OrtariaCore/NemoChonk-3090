"""Contrôles reproductibles, entièrement hors ligne et sur CPU."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from build_tasks import corpus
from checks import ROOT, grade, same
from compare import load_run, paired, wilson
import run_tasks as harness


class TestBanc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks,cls.digest = harness.dataset()
        cls.by_id = {t['id']:t for t in cls.tasks}

    def test_rebuild(self):
        fresh = json.loads(json.dumps(corpus()))
        self.assertTrue(same(fresh,self.tasks))
        self.assertEqual(len(fresh),60)
        self.assertEqual(sum(len(t.get('tests', [])) for t in fresh),218)

    def test_negative_controls(self):
        for t in self.tasks:
            with self.subTest(id=t['id']):
                kind = t['category']
                if kind=='python':
                    bad = "def "+t['function']+"(*args): return 'invalide'"
                elif kind=='francais':
                    bad = 'Cette réponse ignore délibérément les consignes.'
                elif kind=='json':
                    bad = json.dumps(dict(t['expected'],intrus=True))
                else:
                    bad = '0'+t['expected']
                self.assertFalse(grade(t,bad)[0])
                self.assertFalse(grade(t,'')[0])

    def test_precise(self):
        # Égalités et types ambigus en Python / JSON.
        self.assertFalse(same(1,True))
        self.assertFalse(same([[]],[{}]))
        j = self.by_id['J01']
        for bad in ['{"ref":"AR-071","articles":5,"net_centimes":2402}',
                    '{"ref":"AR-071","articles":5.0,"net_centimes":2401}',
                    '{"ref":"AR-071","articles":5,"articles":5,"net_centimes":2401}',
                    '{"ref":"AR-071","articles":5,"net_centimes":NaN}']:
            self.assertFalse(grade(j,bad)[0])
        f = self.by_id['F01']
        self.assertIn('lexique',grade(f,'Le musée sera fermé mardi before your school holidays.')[1])
        self.assertIn('interdit',grade(f,'Le musée sera fermé mardi prochain pour des travaux.')[1])
        self.assertFalse(grade(f,'Le musée sera fermé mardi.')[0])
        self.assertFalse(grade(self.by_id['F04'],'sous la lune sentier en la nuit')[0])
        self.assertFalse(grade(self.by_id['M01'],'La réponse est 5.')[0])

    def test_confinement(self):
        t = dict(function='f',category='python',tests=[[[],True]])
        for op in ('open("fichier_interdit","w")','__import__("os").fork()'):
            self.assertIn('PermissionError',grade(t,'def f():\n '+op+'\n return True')[1])
        self.assertTrue(grade(t,'import os\ndef f():return set(os.environ) <= {"LC_ALL"}')[0])
        self.assertFalse(grade(t,'def f():\n while True: pass')[0])

    def test_links(self):
        for t in self.tasks[-5:]:
            a,b,c = t['evidence']
            self.assertEqual(a[1],b[0])
            self.assertEqual(b[1],c[0])
            for item in (a,b,c):
                self.assertEqual(t['prompt'].count(' | '.join(map(str,item))+'\n'),1)
                self.assertEqual(t['prompt'].count(item[0]),2)
        self.assertEqual([t['expected'] for t in self.tasks[-5:]],
                         ['36935','20:31','660','48','R445/50'])

    def test_resume(self):
        # Une interruption simulée entre deux questions. Jamais de requête réseau.
        cfg = harness.config('http://127.0.0.1:8080', 'mistral-5-nano',self.digest)
        ref = harness.config('https://openrouter.ai/api/v1',harness.REFERENCE,self.digest)
        for k in harness.COMMON:
            self.assertEqual(cfg['parameters'][k],ref['parameters'][k])
        self.assertFalse(cfg['parameters']['thinking'])
        self.assertEqual(ref['parameters']['reasoning'],{'effort':'minimal'})
        subset = [self.by_id[k] for k in ['M01','M02']]
        def response(t):
            r = Mock(status_code=200)
            r.json.return_value = {'choices':[{'message':{'content':t['expected']},'finish_reason':'stop'}]}
            return r
        with tempfile.TemporaryDirectory(dir=ROOT) as wd, contextlib.redirect_stdout(io.StringIO()), \
                patch('requests.Session.post',side_effect=[response(subset[0]),RuntimeError("interruption"),
                                                          response(subset[1])]) as post:
            folder = Path(wd)
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                harness.run(folder,cfg,subset,'',False)
            first = (folder/'raw'/'M01.json').read_bytes()
            harness.run(folder,cfg,subset,'',False)
            self.assertEqual(first,(folder/'raw'/'M01.json').read_bytes())
            with patch('run_tasks.score',side_effect=AssertionError('recalcul inattendu')):
                harness.run(folder,cfg,subset,'',False)
            harness.run(folder,cfg,subset,'',True)
            self.assertEqual(post.call_count,3)
            for call,t in zip(post.call_args_list,[subset[0],subset[1],subset[1]]):
                self.assertEqual(call.kwargs['json']['messages'],[{'role':'user','content':t['prompt']}])
            with self.assertRaisesRegex(RuntimeError,'autre tag'):
                harness.run(folder,ref,subset,'',False)

    def test_agreement(self):
        a,b = {},{}
        for k,x,y in [('A',1,0),('B',0,1),('C',0,0),('D',1,1)]:
            a[k] = dict(score=x,text=str(x))
            b[k] = dict(score=y,text=str(y))
        self.assertEqual(paired(a,b,list(a)),(['B'],['A'],2,2))
        self.assertAlmostEqual(wilson(60,60)[0],0.939828,places=5)

    def test_reference(self):
        rows = load_run('ref_openrouter',self.tasks,self.digest)
        raw = harness.RESULTS/'ref_openrouter'/'raw'
        seen = set()
        for t in self.tasks:
            k = t['id']
            record = json.loads((raw/(k+'.json')).read_text())
            self.assertEqual(record['raw']['model'],harness.REFERENCE)
            seen.add(record['raw']['id'])
            row = rows[k].copy()
            content = row.pop('text')
            self.assertEqual(row,harness.score(t,record))
            self.assertEqual(row['provider'],'Mistral')
            self.assertEqual(row['finish_reason'],'stop')
            self.assertTrue(content)
            self.assertGreater(row['reasoning_tokens'],0)
            if t['category']=='long':
                self.assertTrue(6000<=row['prompt_tokens']<=8000)
        self.assertEqual(len(seen),60)


if __name__ == '__main__':
    unittest.main()
