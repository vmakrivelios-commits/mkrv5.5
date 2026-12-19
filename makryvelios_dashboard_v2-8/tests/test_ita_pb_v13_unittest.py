"""Synthetic-only exact enumeration reference; does not execute the Triptsis data."""
import sys, pathlib, unittest, itertools, copy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from ita_advanced import Model, execute, run_one, REGISTRY
from ita_pb_v13 import primary, canonical, reversal_envelope, family_certificate, portfolio_feasible, rule_pick, direct_opposite

EPS=1e-6
GUARD=2e-7
def fixture(seed):
    r=np.random.default_rng(seed)
    n=7
    f=pd.DataFrame(dict(id=[f'p{i}' for i in range(n)],call=['a']*n,ben=[f'b{i}' for i in range(n)],cost=r.integers(1,4,n)*1e6,
                       c1=r.integers(4,10,n),c2=r.integers(4,10,n),eligible=[1]*6+[0],cat=['M']*n))
    if seed==0:
        f['cost']=1e6; f['c1']=[8,8,7,7,5,5,9]; f['c2']=[8,8,7,7,5,5,9]
    cfg=dict(id='id',call='call',beneficiary='ben',cost='cost',criteria=['c1','c2'],eligible='eligible',weights=[.5,.5],budgets={'a':3e6},
             caps={b:3e6 for b in f.ben},score_floor=0,time_limit=10,max_solves=2000,evidence_mode='synthetic_fixture',approval_note='Synthetic exhaustive oracle')
    return f,cfg

def all_feasible(m,extra):
    return np.array([a for a in itertools.product((0,1),repeat=m.n) if portfolio_feasible(m,a,extra)],bool)

class TestPB13(unittest.TestCase):
    def test_exhaustive(self):
        for seed in range(14):
            f,cfg=fixture(seed);m=Model(f,cfg);a=np.array([1,0,1,0,0,0,0],bool)
            C=m.col('c1')
            for kind,q,lam in [('none',0,0),('ratio',.6,.15),('count',.4,.08)]:
                with self.subTest(seed=seed,kind=kind):
                    obj=m.s*(1+lam*(C-C.mean())/10);ex=m.policy(kind,C>=7,q)
                    P=all_feasible(m,ex); z=max(P@obj)
                    pr=primary(m,obj,ex,GUARD);self.assertAlmostEqual(pr['primary_value'],z,places=7)
                    E=P[P@obj>=z-EPS]
                    H=np.sum(E!=a,axis=1); best=E[H==H.min()]; expected=max(tuple(x.astype(int)) for x in best)
                    ca=canonical(m,obj,ex,pr,a,EPS,GUARD,32,4)
                    self.assertTrue(ca['tertiary_complete']);self.assertEqual(tuple(ca['selected']),expected)
                    ref=np.array(pr['selected'],bool)
                    for e in [EPS,.01,.5,1.0,2.0]:
                        c=reversal_envelope(m,obj,ex,ref,z,pr['primary_upper_bound'],e,GUARD,32)
                        outer=P[P@obj>=z-e-GUARD-1e-9]; inner=P[P@obj>=pr['primary_upper_bound']-e+GUARD-1e-9]
                        for i,status in enumerate(c['status_by_project']):
                            if status=='reversible': self.assertTrue(np.any(inner[:,i]!=ref[i]))
                            elif status=='fixed_in': self.assertTrue(np.all(outer[:,i]))
                            elif status=='fixed_out': self.assertTrue(np.all(~outer[:,i]))
                            elif status=='boundary_unresolved': self.assertTrue(np.any(outer[:,i]!=ref[i]))
                            else:self.fail('Unexpected unresolved on small model')
                        self.assertEqual(sum(c['counts'].values()),m.n)
                        if e==EPS:
                            d=direct_opposite(m,obj,ex,ref,pr,e,GUARD,list(m.ids),c)
                            self.assertEqual(len(d),m.n)
    def test_permutation_and_slack(self):
        f,cfg=fixture(0); ref_ids=['p0','p2','p4']; results=[]
        for F in (f,f.sample(frac=1,random_state=8)):
            m=Model(F,cfg); anchor=np.isin(m.ids,ref_ids); C=m.col('c1')
            for ex in ([],m.policy('ratio',C>=0,.2)):
                pr=primary(m,m.s,ex,GUARD);ca=canonical(m,m.s,ex,pr,anchor,EPS,GUARD,32,4)
                results.append(sorted(m.ids[np.array(ca['selected'],bool)].tolist()))
        self.assertTrue(all(x==results[0] for x in results))
    def test_cap_unresolved(self):
        f,cfg=fixture(0);m=Model(f,cfg);pr=primary(m,m.s,[],GUARD)
        m.max_solves=len(m.logs)
        c=reversal_envelope(m,m.s,[],pr['selected'],pr['primary_value'],pr['primary_upper_bound'],EPS,GUARD,32)
        self.assertEqual(c['counts']['unresolved'],m.n)
        self.assertEqual(c['stop'],'solve_budget_exhausted')
    def test_infeasible_and_timeout(self):
        from ita_pb_v13 import row
        f,cfg=fixture(0);m=Model(f,cfg)
        self.assertFalse(primary(m,m.s,[row(np.ones(m.n),m.n+1)],GUARD)['feasible'])
        pr=primary(m,m.s,[],GUARD)
        def fake(*args,**kwargs):
            m.logs.append(dict(solve=len(m.logs)+1,status=1,gap=None,dual_bound=None,objective=None,message='synthetic timeout'))
            raise ValueError('Solver not verified optimal: synthetic timeout')
        m.solve=fake
        c=reversal_envelope(m,m.s,[],pr['selected'],pr['primary_value'],pr['primary_upper_bound'],EPS,GUARD,32)
        self.assertEqual(c['counts']['unresolved'],m.n)
        self.assertEqual(c['stop'],'solver_unverified')
    def test_family_and_rule(self):
        a,b=family_certificate([['fixed_in','fixed_out','fixed_in','reversible','unresolved'],['fixed_in','fixed_out','fixed_out','fixed_in','fixed_in']])
        self.assertEqual(a,['forced_selected_all','forced_rejected_all','forced_policy_switch','other_nonfixed','unresolved'])
        rows=[dict(id=k,feasible=True,upper_coverage_pct=60,nominal_loss_pct=.05) for k in ['a','b']]
        self.assertIsNone(rule_pick(rows,.1,0)[0])
    def test_rpm_global_dominance_against_complete_enumeration(self):
        from ita_pb_rpm import challenge,vertices
        tested=0
        for seed in range(10):
            f,cfg=fixture(seed);m=Model(f,cfg); P=all_feasible(m,[])
            for delta in (0.,.1,.25,.5,1.):
                V=vertices(m,delta); val=P@V.T
                for i,x in enumerate(P):
                    gains=val-val[i]
                    exact=bool(np.any((gains.min(axis=1)>=-1e-10)&(gains.max(axis=1)>EPS)))
                    r=challenge(m,x,V,EPS,GUARD)
                    self.assertEqual(r['status'],'dominance_witness' if exact else 'no_epsilon_dominator_certified',
                                     (seed,delta,i,r))
                    if exact:
                        witness=np.array([k=='1' for k in r['witness_bits']])
                        self.assertTrue(portfolio_feasible(m,witness,[]))
                        self.assertTrue(np.all(V@(witness.astype(int)-x.astype(int))>=-GUARD/8))
                    tested+=1
        print(f'RPM exact exhaustive portfolio challenges: {tested}')
    def test_rpm_unverified_not_certified(self):
        from ita_pb_rpm import challenge,vertices
        f,cfg=fixture(0);m=Model(f,cfg);x=m.solve();m.max_solves=len(m.logs)
        self.assertEqual(challenge(m,x,vertices(m,.25),EPS,GUARD)['status'],'unresolved')
    def test_rpm_conditional_slice_complete(self):
        from ita_pb_rpm import select_slice, slice_assignments, nondominated_slice, vertices, exact_slice
        f,cfg=fixture(0);m=Model(f,cfg);a=m.solve()
        target=list(m.ids)
        idx=select_slice(m,a,target,6)
        self.assertEqual(len(idx),6)
        P,fixed,keep=slice_assignments(m,a,idx)
        F=all_feasible(m,[])
        self.assertEqual({tuple(x) for x in P},{tuple(x[idx]) for x in F})
        for d in (0.,.1,.25,.5,1.):
            V=vertices(m,d)[:,idx]; val=P@V.T
            expected=np.array([not np.any(((val-y).min(1)>=-1e-10)&((val-y).max(1)>EPS)) for y in val])
            inn,out=nondominated_slice(P,V,EPS,GUARD)
            self.assertTrue(np.array_equal(inn,expected) and np.array_equal(out,expected))
        S=[dict(id='L0',kind='none',q=0.,category=None,**{'lambda':0.}),dict(id='L1',kind='ratio',q=.5,category=None,**{'lambda':.2})]
        C=m.col('c1')
        r=exact_slice(m,a,target,6,[0.,.25,1.],EPS,GUARD,S,C,C>=7,m.f['cat'].to_numpy())
        self.assertEqual(r['status'],'conditional_enumeration_complete')
        self.assertTrue(all(z['rpm_numerical_set_agreement'] for z in r['aggregate']))
        pm=Model(f.sample(frac=1,random_state=42),cfg); pa=np.isin(pm.ids,m.ids[a])
        pidx=select_slice(pm,pa,target,6)
        self.assertEqual(list(m.ids[idx]),list(pm.ids[pidx]))
    def test_native_integration_cache_and_legacy(self):
        f,cfg=fixture(0);m=Model(f,cfg);r=m.solve()
        scs=[dict(id='L0',kind='none',q=0.,category=None,**{'lambda':0.}),dict(id='L1',kind='ratio',q=.5,category=None,**{'lambda':.2})]
        legacy=dict(need_column='c1',need_threshold=7,category_column='cat',scenarios=scs,families=[['L0','L1'],['L1']],final='L1')
        old=run_one(Model(f,cfg),'PB',legacy)
        self.assertNotIn('v13',old['details'])
        p=copy.deepcopy(legacy);p['v13_validation']=dict(reference_selected_ids=m.ids[r].tolist(),reference_nominal_value=float(m.s@r),
          numeric_epsilon=EPS,bound_guard=GUARD,absolute_epsilons=[.01,.5],relative_epsilons=[1e-6],max_batch_rounds=16,
          lex_block_bits=4,loss_ceiling_pct=10.,coverage_margins_pp=[0.,.1],q_sensitivity=True,direct_target_ids=list(m.ids[:6]),direct_sample_per_policy=2,rpm_benchmark_deltas=[0.,.25,1.],rpm_exact_slice_size=6)
        conf=dict(common=cfg,methods={'PB':p},scope='scoped_components',scope_note='Synthetic only',excluded={k:'Not requested' for k in REGISTRY if k!='PB'})
        data={}
        def cache(k,r):
            if r is None:return data.get(k)
            data[k]=copy.deepcopy(r)
        t,d=execute(f,conf,cache)
        self.assertEqual(len(t['ITA-PB canonical scenario outcomes']),2)
        self.assertEqual(len(t['ITA-PB scenario envelope counts']),12)
        self.assertEqual(len(t['ITA-PB Q sensitivity']),2)
        self.assertFalse(d['PB']['v13']['full_rpm_executed'])
        self.assertEqual(len(t['ITA-PB RPM challenge summary']),3)
        self.assertEqual(len(t['ITA-PB RPM conditional slice']),3)
        self.assertTrue((t['ITA-PB RPM challenge summary']['unresolved']==0).all())
        # Method cache removed: replay every substage, preserving solver ordering.
        del data['PB'];t2,d2=execute(f,conf,cache)
        self.assertEqual(d,d2);self.assertTrue(t['ITA solver register'].equals(t2['ITA solver register']))
        self.assertEqual(sum(d['PB']['v13']['S1_certificates']['numeric']['counts'].values()),len(f))
if __name__=='__main__':unittest.main(verbosity=2)
