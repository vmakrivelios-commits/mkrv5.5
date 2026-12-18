"""Approved finite-policy ITA-PB round-specific optimiser (RC5 candidate).
No data generation. Initial feasible family is established by actual MILP status.
Each later solve is new, under explicit representative fixation if requested.
It must preserve the initial unrestricted optimal objective for that same scenario.
No claim of all-optima robustness from representative unanimity.
"""
from __future__ import annotations
import re, math
import numpy as np
import pandas as pd
from ita_certification import equity

def require(test, message):
    if not test: raise ValueError(message)

def number(v, name, lo, hi=None):
    require(type(v) in (float,int) and math.isfinite(v) and v>=lo and (hi is None or v<=hi), 'Invalid '+name)
    return float(v)

def validate(p, m):
    required={'need_column','need_threshold','category_column','scenarios','rounds','final_candidates','fixation','objective_tolerance','alternative_optima','stress_tests'}
    require(isinstance(p,dict) and set(p)==required,'RC5 PB requires exact explicit round-specific schema; see ITA_RC5_GUIDE.md')
    require(p['fixation'] in ('none','representative_verified'),'Explicit fixation mode required')
    tol=number(p['objective_tolerance'],'objective tolerance',1e-12)
    C=m.col(p['need_column'],0,10)
    require(p['category_column'] in m.f and not m.f[p['category_column']].isna().any(),'Missing category mapping')
    cats=m.f[p['category_column']].astype(str).to_numpy()
    tau=number(p['need_threshold'],'need threshold',0,10)
    scenarios=p['scenarios']; require(isinstance(scenarios,list) and 1<=len(scenarios)<=200,'Require 1-200 explicit scenarios')
    sc={}
    for s in scenarios:
        require(isinstance(s,dict) and set(s)=={'id','lambda','kind','q','category'},'Scenario fields must be id, lambda, kind, q, category')
        key=s['id']; require(isinstance(key,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,60}',key) and key not in sc,'Invalid or duplicate scenario ID')
        number(s['lambda'],'need priority',0,10); number(s['q'],'quota',0,1)
        require(s['kind'] in ('none','ratio','abs','count','catshare'),'Unknown policy rule')
        if s['kind']=='catshare':require(isinstance(s['category'],str) and s['category'] in cats,'Unknown category for category-share constraint')
        else:require(s['category'] is None,'Category must be null for non-category rule')
        if s['kind']=='none':require(s['q']==0,'No-rule quota must be zero')
        sc[key]=s
    signatures=[(s['lambda'],s['kind'],s['q'],s['category']) for s in scenarios]
    require(len(set(signatures))==len(signatures),'Duplicate scenario settings')
    base=[k for k,s in sc.items() if s['kind']=='none' and s['lambda']==0]
    require(len(base)==1,'Exactly one no-rule zero-lambda reference required')
    rounds=p['rounds']; require(isinstance(rounds,list) and 1<=len(rounds)<=12,'Explicit 1-12 round families before final singleton')
    for r in rounds:require(isinstance(r,list) and r and all(isinstance(k,str) for k in r) and len(set(r))==len(r) and set(r)<=set(sc),'Invalid candidate family')
    require(set(rounds[0])==set(sc) and all(set(b)<=set(a) for a,b in zip(rounds,rounds[1:])),'Candidate families must be nested and begin with all scenarios')
    final=p['final_candidates']; require(isinstance(final,list) and final and len(set(final))==len(final) and set(final)<=set(rounds[-1]),'Supply ordered final candidates contained in every family; no automatic unapproved fallback')
    alt=p['alternative_optima']; require(isinstance(alt,dict) and set(alt)=={'project_ids','objective_tolerance'},'Explicit opposite-decision target list and tolerance required')
    ids=alt['project_ids']; targets=m.ids.tolist() if ids=='all' else ids
    require(isinstance(targets,list) and all(isinstance(i,str) for i in targets) and len(set(targets))==len(targets) and set(targets)<=set(m.ids),'Opposite checks require exact approved IDs or all')
    alt_tol=number(alt['objective_tolerance'],'alternative objective tolerance',1e-12)
    stress=p['stress_tests']; require(isinstance(stress,list) and len(stress)<=100,'Explicit stress list, max 100')
    stress_ids=set()
    for a in stress:
        require(isinstance(a,dict) and set(a)=={'id','weights','score_floor','need_threshold','criterion_offsets'},'Stress inputs must be explicit')
        require(isinstance(a['id'],str) and re.fullmatch(r'[A-Za-z0-9_-]{1,60}',a['id']) and a['id'] not in stress_ids,'Invalid stress ID');stress_ids.add(a['id'])
        require(isinstance(a['weights'],list) and len(a['weights'])==m.k and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in a['weights']) and abs(sum(a['weights'])-1)<1e-8,'Stress weights must sum to 1')
        number(a['score_floor'],'stress score floor',0,10);number(a['need_threshold'],'stress need threshold',0,10)
        require(isinstance(a['criterion_offsets'],dict) and set(a['criterion_offsets'])<=set(m.cfg['criteria']),'Unknown criterion offset')
        for v in a['criterion_offsets'].values():number(v,'criterion offset',-10,10)
        require(not a['criterion_offsets'] or m.mode in ('assumption_based','synthetic_fixture'),'Score stresses are assumption-based, not observed')
    worst=sum(map(len,rounds))+1+len(targets)+len(stress)
    require(worst<=m.max_solves-len(m.logs),'RC5 PB worst-case solver count exceeds remaining approved limit: '+str(worst))
    return C,cats,tau,sc,rounds,final,base[0],targets,tol,alt_tol

def policy_inputs(m, s, C, cats, tau):
    obj=m.s*(1+s['lambda']*(C-C.mean())/10)
    mask=cats==s['category'] if s['kind']=='catshare' else C>=tau
    return obj, m.policy(s['kind'],mask,s['q'])

def stats(m,x,C,cats,tau,s,obj,round_no,fix):
    eq=equity(m,x,C,cats);eq['equity_status']=eq.pop('status')
    total=float(m.cost@x);need_amount=float(m.cost@(x&(C>=tau)))
    return {'round':round_no,'scenario':s['id'],'kind':s['kind'],'lambda':s['lambda'],'q':s['q'],'category':s['category'],
            'status':'optimal','fixed_before':len(fix),'policy_objective':float(obj@x),'equity_index':need_amount/total if total>0 else None,'need_amount_eur':need_amount*1e6,'absorption':total/float(m.B.sum()) if m.B.sum()>0 else None,**m.metrics(x),**eq}

def adaptive(m,p):
    from ita_advanced import Model
    C,cats,tau,sc,rounds,final_candidates,base_id,targets,tol,alt_tol=validate(p,m)
    # First family screening also obtains the unrestricted reference optimum.
    X={}; opt={}; records=[]; screen=[]; matrices={}; summaries=[]; project={}
    fixed={}; first=np.zeros(m.n,dtype=int); previously_stable=np.zeros(m.n,dtype=bool)
    for name in rounds[0]:
        s=sc[name]; obj,extra=policy_inputs(m,s,C,cats,tau)
        x=m.solve(obj,extra=extra,allow_infeasible=True)
        log=m.logs[-1]
        entry={'scenario':name,'kind':s['kind'],'lambda':s['lambda'],'q':s['q'],'category':s['category'],
               'status':'infeasible' if x is None else 'optimal','solver_status':log['status'],'gap':log['gap'],'message':log['message']}
        screen.append(entry)
        if x is not None:
            X[name]=x; opt[name]=float(obj@x); records.append(stats(m,x,C,cats,tau,s,obj,1,{}))
    require(base_id in X,'Nominal reference infeasible; no policy family')
    final=next((k for k in final_candidates if k in X),None)
    require(final is not None,'No approved final candidate is feasible; do not silently select an alternative')
    # Explicit final fallback order is an approved scientific choice, not post-result optimisation.
    family_runs=[([k for k in r if k in X],r) for r in rounds]+[([final],[final])]
    require(all(f for f,_ in family_runs),'A prespecified round has no feasible scenario; revise approved family')
    final_x=None
    for j,(family,requested) in enumerate(family_runs,1):
        used_fixed=fixed.copy() if j>1 and p['fixation']=='representative_verified' else {}
        current={}
        if j==1:
            current={k:X[k] for k in family}
        else:
            for k in family:
                s=sc[k]; obj,extra=policy_inputs(m,s,C,cats,tau)
                x=m.solve(obj,extra=extra,force=used_fixed,allow_infeasible=True)
                require(x is not None,'Prior fixation made a feasible scenario infeasible: '+k)
                require(abs(float(obj@x)-opt[k])<=tol,'Round-specific optimum differs from unrestricted objective beyond approved tolerance: '+k)
                require(all(int(x[i])==v for i,v in used_fixed.items()),'Fixed decisions not respected')
                current[k]=x; records.append(stats(m,x,C,cats,tau,s,obj,j,used_fixed))
        arr=np.stack([current[k] for k in family])
        pi=arr.mean(0); stable=(pi==0)|(pi==1)
        newly=(first==0)&stable; first[newly]=j
        if p['fixation']=='representative_verified':
            require(not (previously_stable&~stable).any(),'Previously fixed unanimity lost')
            for i in np.flatnonzero(stable):fixed[int(i)]=int(pi[i])
        previously_stable=stable.copy()
        summaries.append({'round':j,'requested_scenarios':len(requested),'feasible_scenarios':len(family),
                          'infeasible_removed':len(requested)-len(family),'new_solves':len(requested) if j==1 else len(family),
                          'fixed_before':len(used_fixed),'fixed_after':len(fixed),'green':int((pi==1).sum()),
                          'grey':int((~stable).sum()),'red':int((pi==0).sum()),'new_unanimous':int(newly.sum())})
        project['round_'+str(j)+'_selection_frequency']=pi.tolist()
        for k in family:matrices[f'r{j}_{k}']=current[k].astype(int).tolist()
        if j==len(family_runs):final_x=current[final]
    require(final_x is not None,'Final scenario not executed')
    ss=sc[final]; final_obj,extra=policy_inputs(m,ss,C,cats,tau)
    # Diagnose alternative optima against the original unrestricted final rule, not fixed variables.
    z=float(final_obj@final_x); alt=[]
    for pid in targets:
        i=int(np.flatnonzero(m.ids==pid)[0]); opposite=m.solve(final_obj,extra=extra,force={i:int(not final_x[i])},allow_infeasible=True)
        loss=None if opposite is None else z-float(final_obj@opposite)
        require(loss is None or loss>=-alt_tol,'Forced opposite improves reference optimum')
        alt.append({'project_id':pid,'reference_selected':int(final_x[i]),'opposite_feasible':opposite is not None,'infeasibility_reason':('hard eligibility or quality floor' if not final_x[i] and not m.el[i] else 'solver infeasibility' if opposite is None else None),
                    'objective_loss':loss,'classification':'opposite_infeasible' if opposite is None else 'alternative_within_tolerance' if loss<=alt_tol else 'opposite_worse_than_tolerance'})
    # Sensitivity is explicit deterministic variation, not sampled uncertainty. No fixation is carried into stresses.
    stress=[]
    for a in p['stress_tests']:
        data=m.f.copy(); clipped=0
        for col,shift in a['criterion_offsets'].items():
            v=data[col].to_numpy(float)+shift;clipped+=int(((v<0)|(v>10)).sum());data[col]=np.clip(v,0,10)
        cfg=dict(m.cfg,weights=a['weights'],score_floor=a['score_floor'],max_solves=1)
        sm=Model(data,cfg)
        need=sm.col(p['need_column'],0,10); obj,extra=policy_inputs(sm,ss,need,cats,a['need_threshold'])
        x=sm.solve(obj,extra=extra,allow_infeasible=True)
        offset=len(m.logs);m.logs.extend(dict(v,solve=offset+i+1) for i,v in enumerate(list(sm.logs)))
        row={'stress_id':a['id'],'status':'infeasible' if x is None else 'optimal','clipped_cells':clipped,'score_floor':a['score_floor'],'need_threshold':a['need_threshold']}
        if x is not None:
            eq=equity(sm,x,need,cats);eq['equity_status']=eq.pop('status')
            row.update(sm.metrics(x),common_nominal_utility=float(m.s@x),changed_vs_final=int((x!=final_x).sum()),**eq)
        stress.append(row)
    flip=[]
    for i in range(m.n):
        vals=[abs(s['lambda']-ss['lambda']) for k,s in sc.items() if k in X and all(s[j]==ss[j] for j in ('kind','q','category')) and X[k][i]!=X[final][i]]
        flip.append(min(vals,default=None))
    # Draft equations 6, 8, 9; equal weights over feasible F1 scenarios (not probabilistic).
    baseline=float(m.s@X[base_id]);base_total=float(m.cost@X[base_id]);base_ei=float(m.cost@(X[base_id]&(C>=tau)))/base_total if base_total>0 else None
    for row in records:
        row['price_of_fairness']=(baseline-row['nominal_utility'])/baseline if baseline>0 else None
        row['delta_equity_index']=row['equity_index']-base_ei if base_ei is not None and row['equity_index'] is not None else None
    call_rows=[];d2_bounds=[]
    for k,s in sc.items():
        for i,call in enumerate(m.call):
            ix=m.cidx==i;demand=float(m.cost@(m.el&ix))
            if s['kind']=='abs':
                req=s['q']*min(float(m.B[i]),demand)
                # Conservative per-call upper bound: may identify causes but cannot certify
                # feasibility when cross-call caps and individual indivisibilities interact.
                hi=ix&m.el&(C>=tau)
                per_b=np.bincount(m.bidx,weights=m.cost*hi,minlength=m.nb)
                upper=min(float(m.B[i]),float(np.minimum(m.C,per_b).sum()))
                d2_bounds.append(dict(scenario=k,call=call,required_eur=req*1e6,upper_bound_eur=upper*1e6,necessary_condition_violated=bool(req>upper+1e-7)))
            if k in X:
                chosen=X[k]&ix;total=float(m.cost@chosen);high=float(m.cost@(chosen&(C>=tau)))
                call_rows.append(dict(scenario=k,call=call,kind=s['kind'],priority=s['lambda'],q=s['q'],selected=int(chosen.sum()),cost_eur=total*1e6,budget_eur=float(m.B[i])*1e6,absorption=total/float(m.B[i]) if m.B[i]>0 else None,equity_index=high/total if total>0 else None))
    project['policy_stability_index']=project['round_1_selection_frequency']
    project['flips_vs_reference']=np.stack([v!=X[base_id] for v in X.values()]).sum(0).tolist()
    project.update(decision_round=first.tolist(),min_abs_lambda_change_to_flip=flip,final_changed_vs_unrestricted=(final_x!=X[final]).tolist())
    details={'rc5_adaptive':True,'certification':'Actual reoptimisation of predeclared nested families; representative fixation and objective-preservation only. No all-optima or statistical claim.',
             'reference':base_id,'final':final,'final_candidates':final_candidates,'fallback_used':final!=final_candidates[0],'fixation':p['fixation'],
             'screening':screen,'rounds':summaries,'call_results':call_rows,'absolute_quota_necessary_bounds':d2_bounds,'scenario_results':records,'alternative_optima_checks':alt,'stress_results':stress,'project_details':project,
             'policy_map':{k:v.astype(int).tolist() for k,v in X.items()},'round_policy_map':matrices}
    return final_x,details

def tables_from_details(m, details):
    """Registered, numeric-claim-addressable tables for RC5; project rows remain in frozen order."""
    out={'ITA PB feasibility screen':pd.DataFrame(details['screening']),
         'ITA PB round summary':pd.DataFrame(details['rounds']),
         'ITA PB scenario and equity results':pd.DataFrame(details['scenario_results']),
         'ITA PB round decision matrix':pd.DataFrame({'project_id':m.ids,**details['round_policy_map']}),
         'ITA PB final-choice receipt':pd.DataFrame([{'reference':details['reference'],'final':details['final'],'primary_candidate':details['final_candidates'][0],'fallback_used':details['fallback_used'],'fixation':details['fixation']}])}
    out['ITA PB scenario call outcomes']=pd.DataFrame(details['call_results'])
    if details['absolute_quota_necessary_bounds']:out['ITA PB absolute quota necessary bounds']=pd.DataFrame(details['absolute_quota_necessary_bounds'])
    if details['alternative_optima_checks']:out['ITA PB forced-opposite checks']=pd.DataFrame(details['alternative_optima_checks'])
    if details['stress_results']:out['ITA PB explicit sensitivity']=pd.DataFrame(details['stress_results'])
    return out
