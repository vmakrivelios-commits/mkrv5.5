"""Small synthetic fixtures only. No empirical research, no production approvals."""
import copy, io, itertools, json, sys, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import ita_advanced as ia
from ita_pb_rc5 import adaptive
from ita_pb_publication import figures,manuscript_docx

def fixture():
    f=pd.DataFrame(dict(id=list('abcdef'),call=['A','A','A','B','B','B'],ben=['X','X','Y','Z','W','W'],cost=np.array([4,5,2,3,7,2])*1000000,c1=[9,9,3,9,3,3],c2=[8,6,9,8,7,10],eligible=[1,1,1,1,1,0],category=['high','high','low','high','low','low']))
    c=dict(id='id',call='call',beneficiary='ben',cost='cost',criteria=['c1','c2'],eligible='eligible',weights=[.5,.5],budgets={'A':7000000,'B':8000000},caps={'X':6000000,'Y':3000000,'Z':4000000,'W':7000000},score_floor=5,time_limit=10,max_solves=200,evidence_mode='synthetic_fixture',approval_note='Synthetic QA — no empirical evidence.')
    def sc(k,l,kind,q,category=None):return {'id':k,'lambda':l,'kind':kind,'q':q,'category':category}
    s=[sc('base',0,'none',0),sc('good',.2,'abs',.2),sc('bad',.2,'abs',.95),sc('ratio',.1,'ratio',.35),sc('count',.1,'count',.4),sc('cat',.1,'catshare',.2,'high')]
    p=dict(need_column='c1',need_threshold=6.5,category_column='category',scenarios=s,rounds=[[k['id'] for k in s],['good','bad','ratio']],final_candidates=['bad','good'],fixation='representative_verified',objective_tolerance=1e-7,alternative_optima=dict(project_ids='all',objective_tolerance=1e-7),stress_tests=[dict(id='new_weights',weights=[.2,.8],score_floor=5,need_threshold=6.5,criterion_offsets={'c2':1})])
    return f,c,p

def oracle(f,c,s,p):
    # Independent exhaustive enumeration of the declared objective and constraints.
    val=[];score=f[c['criteria']].to_numpy()@np.array(c['weights']);need=f[p['need_column']].to_numpy();b=f.cost.to_numpy()/1e6
    el=(f.eligible.to_numpy()==1)&(score>=c['score_floor']); obj=score*(1+s['lambda']*(need-need.mean())/10)
    for x0 in itertools.product((0,1),repeat=len(f)):
        x=np.array(x0,dtype=bool)
        if (x&~el).any():continue
        if any(b[(f.call==k)&x].sum()>v/1e6+1e-9 for k,v in c['budgets'].items()):continue
        if any(b[(f.ben==k)&x].sum()>v/1e6+1e-9 for k,v in c['caps'].items()):continue
        high=need>=p['need_threshold'];kind=s['kind'];q=s['q']
        if kind=='abs' and any(b[(f.call==k)&x&high].sum()+1e-9<q*min(v/1e6,b[(f.call==k)&el].sum()) for k,v in c['budgets'].items()):continue
        if kind=='ratio' and any(b[(f.call==k)&x&high].sum()+1e-9<q*b[(f.call==k)&x].sum() for k in c['budgets']):continue
        if kind=='count' and any(((f.call==k)&x&high).sum()+1e-9<q*((f.call==k)&x).sum() for k in c['budgets']):continue
        if kind=='catshare' and b[x&(f.category==s['category'])].sum()+1e-9<q*b[x].sum():continue
        val.append((float(obj@x),x0))
    return val

class NativeRC5(unittest.TestCase):
    def test_rounds_feasibility_and_oracle(self):
        f,c,p=fixture();m=ia.Model(f,c);x,d=adaptive(m,p)
        self.assertEqual(d['final'],'good');self.assertTrue(d['fallback_used'])
        self.assertEqual([r['new_solves'] for r in d['rounds']],[6,2,1])
        self.assertEqual([r['feasible_scenarios'] for r in d['rounds']],[5,2,1])
        for r in d['rounds']:self.assertEqual(r['green']+r['grey']+r['red'],len(f))
        self.assertEqual(d['rounds'][-1]['grey'],0)
        by={s['id']:s for s in p['scenarios']}
        for row in d['screening']:
            vals=oracle(f,c,by[row['scenario']],p)
            self.assertEqual(row['status'],'optimal' if vals else 'infeasible')
        for row in d['scenario_results']:
            vals=oracle(f,c,by[row['scenario']],p);self.assertAlmostEqual(row['policy_objective'],max(v for v,_ in vals),places=7)
            chosen=tuple(d['round_policy_map'][f"r{row['round']}_{row['scenario']}"])
            self.assertIn(chosen,[w for v,w in vals if abs(v-row['policy_objective'])<1e-7])
        final=oracle(f,c,by[d['final']],p);best=max(v for v,_ in final)
        for i,row in enumerate(d['alternative_optima_checks']):
            other=[v for v,w in final if w[i]!=x[i]]
            self.assertEqual(row['opposite_feasible'],bool(other))
            if other:self.assertAlmostEqual(row['objective_loss'],best-max(other),places=7)
        self.assertEqual(d['stress_results'][0]['status'],'optimal')
        self.assertEqual(len(m.logs),sum(r['new_solves'] for r in d['rounds'])+5+1)

    def test_no_fixation_and_invalid_approval(self):
        f,c,p=fixture();p['fixation']='none';x,d=adaptive(ia.Model(f,c),p)
        self.assertTrue(all(r['fixed_before']==r['fixed_after']==0 for r in d['rounds']))
        for changed,match in [(dict(final_candidates=['bad']),'No approved final'),(dict(rounds=[['good']]),'begin with all'),(dict(objective_tolerance=0),'Invalid objective tolerance')]:
            with self.assertRaisesRegex(ValueError,match):adaptive(ia.Model(f,c),dict(p,**changed))
        with self.assertRaisesRegex(ValueError,'solver count'):
            adaptive(ia.Model(f,dict(c,max_solves=2)),p)

    def test_timeout_not_infeasibility(self):
        from types import SimpleNamespace
        f,c,p=fixture()
        with patch.object(ia,'milp',return_value=SimpleNamespace(status=1,x=None,fun=None,message='Time limit')):
            with self.assertRaisesRegex(ValueError,'not verified optimal'):adaptive(ia.Model(f,c),p)

    def test_native_tables_edits_and_figures(self):
        f,c,p=fixture();methods={'S1':{},'S2':{},'S4':{},'PB':p}
        t,d=ia.execute(f,dict(common=c,methods=methods,scope='scoped_components',scope_note='Synthetic QA',excluded={k:'Outside synthetic scope' for k in ia.REGISTRY if k not in methods}))
        self.assertEqual(len(t['ITA portfolio metrics']),4);self.assertEqual(len(t['ITA pairwise comparison']),6)
        self.assertEqual(len(t['ITA PB round decision matrix']),len(f))
        a=figures(t);self.assertEqual(len(a),28)
        with zipfile.ZipFile(io.BytesIO(a['pb_figures.zip'])) as z:self.assertIsNone(z.testzip());self.assertEqual(len(z.namelist()),27)
        doc=manuscript_docx('# Synthetic only\n## Table\n|Method|N|\n|---|---|\n|Synthetic|6|\n![Synthetic caption](native:ITA_PB_pb_rounds.png)',{'ITA_PB_pb_rounds.png':a['pb_rounds.png']})
        with zipfile.ZipFile(io.BytesIO(doc)) as z:
            xml=z.read('word/document.xml');self.assertIn(b'<w:tbl>',xml);self.assertIn(b'Synthetic caption',xml);self.assertTrue(any(k.startswith('word/media/') for k in z.namelist()))
        with self.assertRaisesRegex(ValueError,'native figure'):manuscript_docx('![external](https://example.invalid/x.png)',{})

    def test_legacy_pb(self):
        f,c,p=fixture();s=[p['scenarios'][0],p['scenarios'][1]]
        legacy=dict(need_column='c1',need_threshold=6.5,category_column='category',scenarios=s,families=[['base','good'],['good']],final='good')
        r=ia.run_one(ia.Model(f,c),'PB',legacy);self.assertFalse(r['details'].get('rc5_adaptive',False));self.assertEqual(len(r['solver_log']),2)

    def test_full_44_scenario_qa(self):
        f,c,p=fixture()
        # Synthetic 4 priority levels x 11 rule settings, incl. 16 absolute quota scenarios.
        s=[dict(id=f'L{i}_{k}',**{'lambda':l},kind=kind,q=q,category=cat) for i,l in enumerate([0,.1,.2,.3]) for k,kind,q,cat in [('D0','none',0,None),*[(f'D1_q{int(q*100)}','ratio',q,None) for q in [.35,.4]],*[(f'D2_q{int(q*100)}','abs',q,None) for q in [.25,.3,.35,.4]],*[(f'D3_q{int(q*100)}','count',q,None) for q in [.35,.4]],*[(f'D4_q{int(q*100)}','catshare',q,'high') for q in [.13,.15]]]]
        p.update(scenarios=s,rounds=[[r['id'] for r in s],[r['id'] for r in s if r['lambda']>0],[r['id'] for r in s if r['lambda']>0 and r['kind']=='abs' and r['q'] in [.25,.3]]],final_candidates=['L2_D2_q30','L2_D2_q25'],alternative_optima=dict(project_ids=[],objective_tolerance=1e-7),stress_tests=[])
        m=ia.Model(f,c);x,d=adaptive(m,p)
        self.assertEqual(len(d['screening']),44);self.assertEqual(sum(r['kind']=='abs' for r in d['screening']),16)
        by={z['id']:z for z in s}
        for row in d['scenario_results']:
            vals=oracle(f,c,by[row['scenario']],p);self.assertAlmostEqual(row['policy_objective'],max(v for v,_ in vals),places=7)
        self.assertGreater(len(m.logs),44)

if __name__=='__main__':unittest.main(verbosity=2)
