"""Standard-library unittest against synthetic data; no private data needed."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import ita_advanced as ia
from ita_resume import SolveJournal, SlicePaused, supported_plan


def fixture():
    f=pd.DataFrame({'id':list('abcdef'),'call':['A','A','A','B','B','B'],
        'ben':['X','X','Y','Y','Z','Z'],'cost':[10e6,12e6,7e6,9e6,13e6,8e6],
        'eligible':[1,1,1,1,1,0],'c1':[9,3,7,6,8,10],'c2':[2,10,7,6,3,10]})
    c={'id':'id','call':'call','beneficiary':'ben','cost':'cost','criteria':['c1','c2'],
        'eligible':'eligible','weights':[.5,.5],'budgets':{'A':20e6,'B':20e6},
        'caps':{'X':15e6,'Y':20e6,'Z':15e6},'score_floor':5.,'time_limit':10,
        'max_solves':100,'evidence_mode':'synthetic_fixture','approval_note':'Synthetic test only'}
    cross={'score_halfwidths':[.5,0],'weight_mixes':[0,1],'draws':2,
        'seed':42,'weight_vectors':'vertices','max_random_cells':1000}
    methods={'S1':{'permutation_repeats':3,'seed':19,'objective_tolerance':1e-7},
             'S8':dict(cross,freeze_unanimous=True),'S9':dict(cross,freeze_unanimous=True),'H':cross}
    return f,{'common':c,'methods':methods,'scope':'scoped_components',
              'excluded':{k:'outside synthetic QA' for k in ia.REGISTRY if k not in methods},
              'scope_note':'Synthetic QA only'}


class DiskStore:
    def __init__(self, path): self.path=Path(path)
    def __call__(self,key,value):
        file=self.path/(key+'.json')
        if value is None:
            return json.loads(file.read_text()) if file.exists() else None
        if file.exists(): raise ValueError('Duplicate entry')
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(value,allow_nan=False))
        tmp.replace(file)


class ResumeTests(unittest.TestCase):
    def test_sliced_exactly_matches_continuous(self):
        f,p=fixture()
        expected,expected_diag=ia.execute(f,p)
        real=ia.milp
        with tempfile.TemporaryDirectory() as d, patch.object(ia,'milp',wraps=real) as mock:
            pauses=0
            for batch in range(100):
                cache=DiskStore(d) # fresh journal simulates reload from disk
                j=SolveJournal(cache,1)
                before=mock.call_count
                try: tables,diag=ia.execute(f,p,cache=cache,journal=j)
                except SlicePaused:
                    pauses+=1
                    self.assertEqual(mock.call_count-before,1)
                    continue
                break
            else: self.fail('Never completed')
            self.assertGreater(pauses,3)
            count=len(expected['ITA solver register'])
            self.assertEqual(mock.call_count,count)
            self.assertEqual(len(list(Path(d).glob('*_solve_*.json'))),count)
            self.assertEqual(len(list(Path(d).glob('*.json'))),count+4)
            self.assertEqual(set(tables),set(expected))
            for name in tables:
                pd.testing.assert_frame_equal(tables[name],expected[name])
            self.assertEqual(diag,expected_diag)
            # Fully resumed gate does not call HiGHS.
            with patch.object(ia,'milp',side_effect=AssertionError('unexpected solve')):
                again,_=ia.execute(f,p,cache=DiskStore(d),journal=SolveJournal(DiskStore(d),1))
                for n in tables: pd.testing.assert_frame_equal(again[n],tables[n])

    def test_problem_mismatch(self):
        f,p=fixture()
        with tempfile.TemporaryDirectory() as d:
            cache=DiskStore(d)
            with self.assertRaises(SlicePaused): ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))
            p['common']['time_limit']=11
            with self.assertRaisesRegex(ValueError,'problem/order mismatch'):
                ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))

    def test_bad_vector_does_not_replay(self):
        f,p=fixture()
        with tempfile.TemporaryDirectory() as d:
            cache=DiskStore(d)
            with self.assertRaises(SlicePaused): ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))
            path=next(Path(d).glob('*_solve_*.json'))
            receipt=json.loads(path.read_text()); receipt['x']=[2]*len(f)
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'feasibility'):
                ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))

    def test_failed_solve_not_saved(self):
        f,p=fixture()
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            cache=DiskStore(d)
            with patch.object(ia,'milp',return_value=SimpleNamespace(status=1,x=None,fun=None,message='time limit')):
                with self.assertRaisesRegex(ValueError,'not verified optimal'):
                    ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))
            self.assertEqual(list(Path(d).glob('*.json')),[])

    def test_scope_and_budget(self):
        f,p=fixture()
        plan={'analyses':[{'method':'ita_advanced','params':p}]}
        self.assertTrue(supported_plan(plan))
        other=copy.deepcopy(plan);other['analyses'][0]['params']['methods']['PB']={}
        self.assertFalse(supported_plan(other))
        with self.assertRaises(ValueError): SolveJournal(None,0)
        self.assertFalse(supported_plan({'analyses':[]}))

    def test_nonzero_gap_not_saved(self):
        f,p=fixture()
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            cache=DiskStore(d)
            with patch.object(ia,'milp',return_value=SimpleNamespace(status=0,x=np.zeros(len(f)),fun=0,mip_gap=.01,message='unverified gap')):
                with self.assertRaisesRegex(ValueError,'gap'):
                    ia.execute(f,p,cache=cache,journal=SolveJournal(cache,1))
            self.assertEqual(list(Path(d).glob('*.json')),[])


if __name__=='__main__': unittest.main(verbosity=2)
