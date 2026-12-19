"""Opt-in ITA-PB v13 native certification; legacy RC4 paths unchanged.

All empirical runs require the normal approved scoped Gate 3. Certificate
statements refer to the supplied finite models and declared numerical bands,
not mathematical exactness, stochastic uncertainty or policy preferences.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.sparse import csr_matrix
from ita_certification import equity

def req(ok, msg):
    if not ok:
        raise ValueError(msg)

def number(v, name, lo=0.0, hi=math.inf):
    req(type(v) in (float,int) and math.isfinite(v) and lo<=v<=hi, f"Invalid {name}")
    return float(v)

def row(c, lower=-np.inf, upper=np.inf):
    return csr_matrix(np.asarray(c, float).reshape(1,-1)), lower, upper

def bitvec(x, n):
    a=np.asarray(x)
    req(a.shape==(n,) and np.isin(a,[0,1]).all(),"Invalid portfolio vector")
    return a.astype(bool)

def selected_ids(m, ids):
    req(isinstance(ids,list) and all(isinstance(x,str) for x in ids) and len(ids)==len(set(ids)) and set(ids)<=set(m.ids),"Invalid frozen S1 selected IDs")
    return np.isin(m.ids,ids)

def portfolio_feasible(m, x, constraints, guard=1e-7):
    x=bitvec(x,m.n)
    if (x&~m.el).any() or np.any(m.A@x>m.hi+guard): return False
    for A,L,U in constraints:
        v=csr_matrix(A)@x
        if np.any(v<np.asarray(L)-guard) or np.any(v>np.asarray(U)+guard):return False
    return True

def ledger_call(m,c,extra=(),force=None,allow_infeasible=False,partial=False):
    """Call the identical RC4 Model.solve. Strict primary/secondary, fail-closed
    partial certification: an unverified solver status cannot certify a zero."""
    if len(m.logs)>=m.max_solves:
        if partial: return None,None,"solve_budget_exhausted"
        raise ValueError("Approved solver-call budget exhausted")
    n0=len(m.logs)
    try:
        x=m.solve(c,extra=extra,force=force,allow_infeasible=allow_infeasible)
    except ValueError as exc:
        # Only known nonoptimal status is classified unresolved. Actual modelling
        # and validation errors propagate, so they cannot be disguised as ties.
        if partial and len(m.logs)==n0+1 and str(exc).startswith("Solver not verified optimal"):
            return None,m.logs[-1],"solver_unverified"
        raise
    log=m.logs[-1] if len(m.logs)>n0 else None
    if x is None:
        return None,log,"infeasible"
    req(portfolio_feasible(m,x,extra),"Native candidate infeasible after rounding")
    if force:
        req(all(int(x[i])==v for i,v in force.items()),"Forced assignment mismatch")
    return x,log,"verified"

def upper(log):
    return None if log is None or log.get('dual_bound') is None else float(log['dual_bound'])

def integer_optimum(c, x, log, constant=0):
    """Integer objective: any certified upper bound < incumbent+1 certifies it."""
    k=float(c@x+constant); b=upper(log)
    if b is None or abs(k-round(k))>1e-6 or b+constant<k-1e-5 or b+constant>=k+1-1e-6:
        return False
    return True

def primary(m,obj,extra,guard):
    x,log,status=ledger_call(m,obj,extra,allow_infeasible=True)
    if status=="infeasible": return {"feasible":False}
    v=float(obj@x); b=upper(log)
    req(b is not None and v-guard<=b<=v+guard,
        "Primary optimum lacks a sufficiently tight absolute bound; review tolerance or solver limit")
    return {"feasible":True,"selected":x.astype(int).tolist(),
            "primary_value":v,"primary_upper_bound":max(v,b)}

def reversal_envelope(m,obj,extra,ref,z_lower,z_upper,epsilon,guard,max_rounds,extra_equal=()):
    """Outer envelope for impossibility, inner envelope for feasible witnesses.
    A witness in numerical boundary band is only an unresolved possible reversal.
    Every tested status is tied to actual witness / terminal bound / unresolved.
    """
    ref=bitvec(ref,m.n); remaining=np.ones(m.n,bool)
    states=np.full(m.n,"unresolved",dtype="<U32")
    outer=z_lower-epsilon-guard
    inner=z_upper-epsilon+guard
    rows=list(extra)+[row(obj,outer,np.inf)]+list(extra_equal)
    witnesses=[]; terminal=None; stop="round_cap"
    req(portfolio_feasible(m,ref,extra),"Reference is infeasible")
    req(float(obj@ref)>=outer-1e-9,"Reference falls outside outer envelope")
    for j in range(max_rounds):
        if not remaining.any():
            stop="all_reversed_or_boundary";break
        c=np.where(remaining,1-2*ref.astype(int),0).astype(float)
        k0=int((remaining&ref).sum())
        x,log,status=ledger_call(m,c,rows,partial=True)
        if status!="verified":
            stop=status; terminal={"solve":None if log is None else log['solve'],"status":status};break
        req(float(obj@x)>=outer-1e-8,"Outer envelope numerical violation")
        flips=remaining&(x!=ref); score=float(obj@x)
        val=int(flips.sum()); b=upper(log); u=None if b is None else b+k0
        if val==0:
            if u is not None and u<1-1e-6 and u>=-1e-5:
                states[remaining&ref]="fixed_in";states[remaining&~ref]="fixed_out";remaining[:]=False
                stop="certified_zero_reversals"
            else:stop="uncertified_zero"
            terminal={"solve":log['solve'],"integer_incumbent":val,"integer_upper_bound":u,"status":stop}
            break
        # All flips have a witness. Inner membership uses a conservative guard.
        st="reversible" if score>=inner-1e-9 else "boundary_unresolved"
        states[flips]=st;remaining[flips]=False
        witnesses.append({"solve":log['solve'],"objective_value":score,
                          "integer_incumbent":val,"integer_upper_bound":u,
                          "flipped_ids":m.ids[flips].tolist(),"classification":st,
                          "witness_selected_bits":"".join(np.where(x,"1","0").tolist())})
    return {"epsilon":float(epsilon),"outer_cutoff":float(outer),"inner_cutoff":float(inner),
            "status_by_project":states.tolist(),"witnesses":witnesses,"terminal":terminal,
            "stop":stop,"counts":{k:int((states==k).sum()) for k in
                ("fixed_in","fixed_out","reversible","boundary_unresolved","unresolved")}}

def direct_opposite(m,obj,extra,ref,pr,epsilon,guard,ids,certificate):
    rows=[]; lookup={k:i for i,k in enumerate(m.ids)}
    for k in ids:
        i=lookup[k]; force={i:int(not ref[i])}
        x,log,status=ledger_call(m,obj,extra,force=force,allow_infeasible=True,partial=True)
        bound=upper(log); value=None if x is None else float(obj@x)
        if status=="infeasible": classification="fixed_in" if ref[i] else "fixed_out"
        elif status!="verified": classification="unresolved"
        elif value>=pr['primary_upper_bound']-epsilon+guard-1e-9: classification="reversible"
        elif bound is not None and bound<pr['primary_value']-epsilon-guard-1e-9: classification="fixed_in" if ref[i] else "fixed_out"
        else: classification="boundary_unresolved"
        b=certificate['status_by_project'][i]
        decisive={"fixed_in","fixed_out","reversible"}
        conflict=b in decisive and classification in decisive and b!=classification
        req(not conflict, "Direct-vs-batch certificate contradiction")
        rows.append({"project_id":k,"reference_selected":bool(ref[i]),"batch_status":b,
                     "direct_status":classification,"solver_status":status,"opposite_value":value,
                     "opposite_upper_bound":bound,"loss_from_primary":None if value is None else pr['primary_value']-value,
                     "solve":None if log is None else log['solve']})
    return rows

def metric_bounds(m,obj,extra,pr,epsilon,guard,need):
    # The upper-quintile mean beneficiary success rate is linear in x.
    requested=np.bincount(m.bidx,weights=m.cost,minlength=m.nb)
    bn=[np.unique(need[m.bidx==i]) for i in range(m.nb)]
    if not all(len(a)==1 for a in bn): return {"status":"coverage_not_computable"}
    bn=np.array([a[0] for a in bn]); top=bn>=np.quantile(bn,.8)
    cov=100*m.cost/requested[m.bidx]*top[m.bidx]/top.sum()
    rows=list(extra)+[row(obj,pr['primary_value']-epsilon-guard,np.inf)]
    values={}
    for name,c in (("coverage_upper_pct",cov),("coverage_lower_pct",-cov),("nominal_upper",m.s),("nominal_lower",-m.s)):
        x,log,status=ledger_call(m,c,rows,partial=True)
        u=upper(log)
        if status!="verified" or u is None:
            values[name]=None
        else:
            outward=max(float(c@x),u)+guard
            values[name]=-outward if name.endswith("_lower_pct") or name=="nominal_lower" else outward
    values["status"]="all_bounds_verified" if all(v is not None for v in values.values()) else "unresolved"
    return values


def canonical(m,obj,extra,primary_result,anchor,eps,guard,max_rounds,block_bits):
    """Continuity-preferred lexicographic representative. Stable-ID tertiary
    objective is optimised in bounded integer blocks, avoiding epsilon weights.
    Residual variability established at the actual canonical cutoff (not inner
    epsilon band); unknown positions are included in tertiary block fixing."""
    z=primary_result['primary_value']; b=primary_result['primary_upper_bound']
    r=bitvec(anchor,m.n)
    # Use the verified primal objective bound; declared guard accounts for
    # numerical uncertainty. Do not silently relax the user-selected epsilon.
    cut=z-eps
    e=list(extra)+[row(obj,cut,np.inf)]
    c=(2*r.astype(int)-1).astype(float)
    ref,log,st=ledger_call(m,c,e)
    req(integer_optimum(c,ref,log),"Hamming secondary optimum not certified")
    req(float(obj@ref)>=cut-1e-8,"Secondary violates primary cutoff")
    hval=int(c@ref); hamming=int((ref!=r).sum())
    fixed_extra=e+[row(c,hval,hval)]
    # First identify which positions can vary on this secondary optimum.
    # Exact same cut is enforced here rather than the widened certificate.
    remaining=np.ones(m.n,bool); movable=np.zeros(m.n,bool); terminal=False
    for _ in range(max_rounds):
        if not remaining.any(): terminal=True;break
        cc=np.where(remaining,1-2*ref.astype(int),0).astype(float)
        x,log,st=ledger_call(m,cc,fixed_extra,partial=True)
        if st!="verified":break
        req(float(obj@x)>=cut-1e-8 and int(c@x)==hval,"Residual search violated canonical objectives")
        flips=remaining&(x!=ref)
        if not flips.any():
            if integer_optimum(cc,x,log):
                terminal=True;remaining[:]=False
            break
        movable|=flips;remaining&=~flips
    optional=movable|remaining if not terminal else movable
    # Ineligible positions are unavailable in every stage.
    todo=[i for i in sorted(np.flatnonzero(optional&m.el),key=lambda j:str(m.ids[j]))]
    fixed={}; x=ref.copy(); block_count=0; complete=True
    for off in range(0,len(todo),block_bits):
        group=todo[off:off+block_bits]; cc=np.zeros(m.n)
        cc[group]=2.**np.arange(len(group)-1,-1,-1)
        y,log,st=ledger_call(m,cc,fixed_extra,force=fixed,partial=True)
        if st!="verified" or not integer_optimum(cc,y,log):
            complete=False;break
        req(float(obj@y)>=cut-1e-8 and int(c@y)==hval,"Tertiary violates primary or secondary optimum")
        fixed.update({int(i):int(y[i]) for i in group}); x=y;block_count+=1
    req(portfolio_feasible(m,x,extra) and float(obj@x)>=cut-1e-8 and int(c@x)==hval,"Canonical result reconciliation failed")
    return {"selected":x.astype(int).tolist(),"primary_value_of_representative":float(obj@x),
            "primary_value":z,"primary_upper_bound":b,"primary_cutoff":cut,
            "hamming":hamming,"secondary_integer_value":hval,
            "residual_search_complete":terminal,"residual_movable_count":int(movable.sum()),
            "residual_unresolved_count":int(remaining.sum()),"tertiary_blocks":block_count,
            "tertiary_complete":complete,"representative_status":"stable_id_lexicographic" if complete else "secondary_optimal_residual_unresolved"}

def round_counts(X,families,final):
    req(families and all(f and len(set(f))==len(f) for f in families)
        and set(families[0])==set(X)
        and all(set(b)<=set(a) for a,b in zip(families,families[1:]))
        and final in X and final in families[-1],"Invalid rule-derived families")
    n=len(X[final]); first=np.zeros(n,int); rows=[]; details={}
    for i,f in enumerate(families,1):
        a=np.stack([X[k] for k in f]); p=a.mean(0); stable=(p==0)|(p==1)
        first[(first==0)&stable]=i;details[f'round_{i}_selection_frequency']=p.tolist()
        rows.append({"round":i,"scenarios":len(f),"green":int((p==1).sum()),"red":int((p==0).sum()),"gray":int((~stable).sum())})
    return rows,{"decision_round":first.tolist(),**details}

def family_certificate(states):
    A=np.asarray(states); req(A.ndim==2 and len(A)>0,"Empty certificate family")
    gi=(A=="fixed_in"); ro=(A=="fixed_out")
    green=gi.all(0);red=ro.all(0);forced=gi.any(0)&ro.any(0)
    unknown=np.isin(A,["unresolved","boundary_unresolved"]).any(0)&~(green|red|forced)
    rest=~(green|red|forced|unknown)
    labels=np.full(A.shape[1],"other_nonfixed",dtype="<U32")
    labels[green]="forced_selected_all";labels[red]="forced_rejected_all"
    labels[forced]="forced_policy_switch";labels[unknown]="unresolved"
    return labels.tolist(),{k:int((labels==k).sum()) for k in
      ("forced_selected_all","forced_rejected_all","forced_policy_switch","other_nonfixed","unresolved")}

def rule_pick(rows,limit,margin,weight_tol=1e-10):
    valid=[r for r in rows if r.get("feasible") and r.get("upper_coverage_pct") is not None and r["nominal_loss_pct"]<=limit+weight_tol]
    if not valid:return None,[],[],[]
    best=max(r["upper_coverage_pct"] for r in valid)
    pool=[r for r in valid if r["upper_coverage_pct"]>=best-margin-weight_tol]
    low=min(r["nominal_loss_pct"] for r in pool)
    finalists=[r["id"] for r in pool if r["nominal_loss_pct"]<=low+weight_tol]
    # Do not silently pick between policy ties: output no unique recommendation.
    return (finalists[0] if len(finalists)==1 else None),[r["id"] for r in valid],[r["id"] for r in pool],finalists

def run(m,p,cache=None):
    v=p['v13_validation']
    keys={"reference_selected_ids","reference_nominal_value","numeric_epsilon","bound_guard","absolute_epsilons","relative_epsilons","max_batch_rounds","lex_block_bits","loss_ceiling_pct","coverage_margins_pp","q_sensitivity","direct_target_ids","direct_sample_per_policy"}
    req(isinstance(v,dict) and set(v) in (keys,keys|{"rpm_benchmark_deltas"},keys|{"rpm_benchmark_deltas","rpm_exact_slice_size"}),"Explicit v13 validation configuration required")
    req(set(p)=={"need_column","need_threshold","category_column","scenarios","families","final","v13_validation"},"Invalid v13 policy configuration; legacy all-optima mode cannot be combined")
    eps=number(v['numeric_epsilon'],'numeric epsilon',1e-8,.01)
    guard=number(v['bound_guard'],'bound guard',1e-9,eps/4)
    rounds=v['max_batch_rounds']; bits=v['lex_block_bits']
    req(type(rounds) is int and 1<=rounds<=10000 and type(bits) is int and 1<=bits<=16,"Resource bounds invalid")
    for key in ("absolute_epsilons","relative_epsilons","coverage_margins_pp"):
        req(isinstance(v[key],list) and len(v[key])==len(set(v[key])) and len(v[key])<=20,"Explicit distinct tolerance grid required")
    ae=[number(x,"absolute epsilon",eps) for x in v['absolute_epsilons']]
    re=[number(x,"relative epsilon",0,.1) for x in v['relative_epsilons']]
    margins=[number(x,"coverage margin",0,100) for x in v['coverage_margins_pp']]
    req(0 in margins,"Zero coverage margin required")
    limit=number(v['loss_ceiling_pct'],'loss ceiling',0,100)
    req(type(v['q_sensitivity']) is bool,"Q sensitivity explicit Boolean required")
    C=m.col(p['need_column']); mask=C>=number(p['need_threshold'],'need threshold',0,10)
    cat=m.f[p['category_column']].astype(str).to_numpy()
    anchor=selected_ids(m,v['reference_selected_ids'])
    import hashlib
    targeted=v['direct_target_ids']; req(isinstance(targeted,list) and len(targeted)==len(set(targeted)) and set(targeted)<=set(m.ids),"Invalid direct-check targets")
    sample_n=v['direct_sample_per_policy']; req(type(sample_n) is int and 0<=sample_n<=m.n,"Invalid direct sample size")
    sampled=sorted(m.ids,key=lambda k:hashlib.sha256(("PB13_fixed_sample:"+str(k)).encode()).hexdigest())[:sample_n]
    sampled=[str(k) for k in sampled]
    Z=number(v['reference_nominal_value'],'reference nominal value',1e-12)
    req(portfolio_feasible(m,anchor,[]) and abs(float(m.s@anchor)-Z)<=eps,"Frozen reference mismatch")
    def cached(key, action):
        prior=cache(key,None) if cache else None
        if prior is not None:
            req(prior.get("kind")==key and isinstance(prior.get("solver_log"),list),"Substage cache mismatch")
            req(len(m.logs)+len(prior['solver_log'])<=m.max_solves,"Cached solve budget exceeded")
            for a in prior['solver_log']:
                req(a['solve']==len(m.logs)+1,"Cache solver ordering mismatch");m.logs.append(a)
            return prior['result']
        start=len(m.logs);r=action()
        if cache:cache(key,{"kind":key,"result":r,"solver_log":m.logs[start:]})
        return r
    # Independently revalidate original S1 without replacing reference membership.
    base=cached("PB13_nominal_anchor",lambda:primary(m,m.s,[],guard))
    req(base['feasible'] and abs(base['primary_value']-Z)<=eps,"Frozen S1 utility is not reproduced")
    scs=p["scenarios"]; req(isinstance(scs,list) and scs and len({s['id'] for s in scs})==len(scs),"Invalid scenario list")
    req(all(set(s)=={"id","lambda","kind","q","category"} and isinstance(s["id"],str) for s in scs),"Invalid scenario specification")
    req(set(p['families'][0])=={s['id'] for s in scs} and p['families'][-1]==[p['final']],"Frozen legacy grid mismatch")
    def thresholds(z):
        return [("numeric",eps)]+[(f"abs_{x:.12g}",x) for x in ae]+[(f"rel_{x:.12g}",max(eps,abs(z)*x)) for x in re]
    # Duplicate threshold values are intentionally named separately, using same evidence.
    def score_metrics(x,obj,eq,pr):
        den=float(m.cost[mask].sum()); de=float(m.cost[mask&m.el].sum()); funded=float(m.cost[mask&x].sum())
        loss=100*(Z-float(m.s@x))/Z;req(loss>=-100*eps/Z-1e-10,"Policy improves reproduced S1 beyond tolerance")
        return {"nominal_loss_pct":loss,"upper_coverage_pct":None if eq.get('status')!='computed' else 100*eq['top_need_success_rate'],
                "target_amount_coverage_pct":None if den==0 else funded/den*100,"target_eligible_amount_coverage_pct":None if de==0 else funded/de*100,
                "target_count_coverage_pct":None if not mask.any() else 100*int((mask&x).sum())/int(mask.sum()),
                "policy_objective":float(obj@x),"primary_optimum":pr['primary_value'],**m.metrics(x)}
    X={}; summary=[]; eqs={}; certs={}; canon={}; qrows=[]; qmap={}; qcanon={}
    primaries={}; bounds=[]; directs={}; direct_summary=[]
    def cert_one(key,obj,extra,pr):
        ep_ref=bitvec(pr['selected'],m.n); result={}; seen={}
        for ti,(label,e) in enumerate(thresholds(pr['primary_value'])):
            if e not in seen:
                seen[e]=cached(f"PB13_{key}_cert_{ti:02d}",lambda:reversal_envelope(m,obj,extra,ep_ref,pr['primary_value'],pr['primary_upper_bound'],e,guard,rounds))
            cr=seen[e]
            req(sum(cr['counts'].values())==m.n and len(cr['status_by_project'])==m.n,"Incomplete certificate partition")
            result[label]=cr
        return result
    def check_direct(key,name,obj,extra,pr,cert,ids):
        ids=list(dict.fromkeys(ids))
        dr=cached(f"PB13_{key}_direct",lambda:direct_opposite(m,obj,extra,bitvec(pr['selected'],m.n),pr,eps,guard,ids,cert))
        directs[name]=dr
        certain={"fixed_in","fixed_out","reversible"}
        direct_summary.append({"id":name,"tested":len(dr),"both_decisive":sum(r['direct_status'] in certain and r['batch_status'] in certain for r in dr),
                               "direct_unresolved":sum(r['direct_status'] not in certain for r in dr),"contradictions":0})
    s1cert=cert_one("S1",m.s,[],base)
    check_direct("S1","S1",m.s,[],base,s1cert["numeric"],targeted+sampled)
    qbase=None; Q=None
    if v['q_sensitivity']:
        req(p['need_column'] in m.cfg['criteria'],"Q requires need criterion in nominal criteria mapping")
        i=m.cfg['criteria'].index(p['need_column']); req(m.w[i]<1,"Q undefined if need weight is 1")
        Q=(m.s-m.w[i]*C)/(1-m.w[i]);req(np.isfinite(Q).all() and (Q>=-1e-8).all(),"Invalid Q")
        qbase=cached("PB13_Q_nominal",lambda:primary(m,Q,[],guard))
        req(qbase['feasible'] and qbase['primary_value']>0,"Invalid Q reference")
    for index,s in enumerate(scs):
        name=s['id']; lam=number(s['lambda'],'need priority',0)
        mm=(cat==s['category']) if s['kind']=='catshare' else mask
        extra=m.policy(s['kind'],mm,s['q'])
        obj=m.s*(1+lam*(C-C.mean())/10)
        pr=cached(f"PB13_{index:03d}_primary",lambda:primary(m,obj,extra,guard))
        if not pr['feasible']:
            summary.append({"id":name,"feasible":False})
        else:
            ca=cached(f"PB13_{index:03d}_canonical",lambda:canonical(m,obj,extra,pr,anchor,eps,guard,rounds,bits))
            x=bitvec(ca['selected'],m.n); X[name]=x;canon[name]=ca;eqs[name]=equity(m,x,C,cat)
            summary.append({"id":name,"feasible":True,"representative_status":ca['representative_status'],"hamming_from_S1":ca['hamming'],**score_metrics(x,obj,eqs[name],pr)})
            primaries[name]=pr
            certs[name]=cert_one(f"{index:03d}",obj,extra,pr)
            br=cached(f"PB13_{index:03d}_bounds",lambda:metric_bounds(m,obj,extra,pr,eps,guard,C))
            bounds.append({"id":name,**br})
            check_direct(f"{index:03d}",name,obj,extra,pr,certs[name]["numeric"],sampled)
        if Q is not None:
            qo=Q*(1+lam*(C-C.mean())/10)
            qp=cached(f"PB13_{index:03d}_qprimary",lambda:primary(m,qo,extra,guard))
            if not qp['feasible']:qrows.append({"id":name,"feasible":False});continue
            qc=cached(f"PB13_{index:03d}_qcanonical",lambda:canonical(m,qo,extra,qp,anchor,eps,guard,rounds,bits))
            qx=bitvec(qc['selected'],m.n);qeq=equity(m,qx,C,cat);qmap[name]=qx.astype(int).tolist();qcanon[name]=qc
            qrows.append({"id":name,"feasible":True,"representative_status":qc['representative_status'],
                          "Q_utility":float(Q@qx),"Q_loss_pct":100*(qbase['primary_value']-float(Q@qx))/qbase['primary_value'],
                          **score_metrics(qx,qo,qeq,qp)})
    req(X,"No feasible policies")
    choice,eligible,coverage_ties,finalists=rule_pick(summary,limit,0)
    fam=[list(X)]
    for f in (eligible,coverage_ties,finalists):
        if f and set(f)!=set(fam[-1]):fam.append(f)
    # A legacy output requires a representative. If the declared preference rule
    # ties or has no admissible policy, use the preapproved fallback ONLY as an
    # output witness and explicitly do not recommend it.
    endpoint=choice or (p['final'] if p['final'] in X else None)
    if choice is None:
        req(endpoint is not None,"No uniquely selected policy and no feasible illustrative fallback")
        fam=[list(X),[endpoint]] if len(X)>1 else [[endpoint]]
    es=next(s for s in scs if s['id']==endpoint)
    ep_obj=m.s*(1+es['lambda']*(C-C.mean())/10)
    ep_extra=m.policy(es['kind'],cat==es['category'] if es['kind']=='catshare' else mask,es['q'])
    check_direct("endpoint_targeted","endpoint_targeted:"+endpoint,ep_obj,ep_extra,primaries[endpoint],certs[endpoint]["numeric"],targeted+sampled)
    # Independent row-order challenge at the nominal policy, chosen witness,
    # and one supplied D4 policy if present. Same frozen ID anchor, same ledger.
    from ita_advanced import Model
    permutation_rows=[]
    test_names=list(dict.fromkeys([next((s['id'] for s in scs if s['kind']=='none' and s['lambda']==0 and s['id'] in X),endpoint),endpoint]+[s['id'] for s in scs if "D4" in s['id'] and s['id'] in X][:1]))
    for j,name in enumerate(test_names):
        spec=next(s for s in scs if s['id']==name)
        def permute():
            order=sorted(range(m.n),key=lambda i:hashlib.sha256(("PB13_permutation:"+str(m.ids[i])).encode()).hexdigest())
            pm=Model(m.f.iloc[order].reset_index(drop=True),m.cfg); pm.logs=m.logs
            pc=pm.col(p['need_column']); pmask=pc>=p['need_threshold']; pcat=pm.f[p['category_column']].astype(str).to_numpy()
            po=pm.s*(1+spec['lambda']*(pc-pc.mean())/10)
            pe=pm.policy(spec['kind'],pcat==spec['category'] if spec['kind']=='catshare' else pmask,spec['q'])
            pp=primary(pm,po,pe,guard); req(pp['feasible'],"Permuted feasible policy reported infeasible")
            pa=selected_ids(pm,v['reference_selected_ids'])
            pk=canonical(pm,po,pe,pp,pa,eps,guard,rounds,bits)
            return {"primary_value":pp['primary_value'],"representative_status":pk['representative_status'],
                    "tertiary_complete":pk['tertiary_complete'],"selected_ids":pm.ids[bitvec(pk['selected'],pm.n)].tolist()}
        pp=cached(f"PB13_permute_{j:02d}",permute)
        changes=len(set(pp['selected_ids'])^set(m.ids[X[name]]))
        agreement=pp['tertiary_complete'] and canon[name]['tertiary_complete'] and abs(pp['primary_value']-primaries[name]['primary_value'])<=guard and changes==0
        permutation_rows.append({"id":name,"primary_value_delta":pp['primary_value']-primaries[name]['primary_value'],
                                 "membership_changes":changes,"status":"agreement" if agreement else "unresolved_or_disagreement"})
    rr,project=round_counts(X,fam,endpoint)
    fc=[]; family_states={}
    labels=list(next(iter(certs.values())))
    for ri,names in enumerate(fam,1):
        for label in labels:
            states,counts=family_certificate([certs[k][label]['status_by_project'] for k in names])
            fc.append({"round":ri,"settings":len(names),"tolerance":label,**counts})
            family_states[f"{ri}:{label}"]=states
    numeric=family_states[f"1:numeric"]
    project["numeric_family_status"]=numeric
    summaries=[{"id":k,"tolerance":label,"epsilon":cr['epsilon'],"stop":cr['stop'],**cr['counts']} for k,cs in [("S1",s1cert),*certs.items()] for label,cr in cs.items()]
    margins_rows=[]
    for margin in margins:
        ch,ad,co,fi=rule_pick(summary,limit,margin)
        margins_rows.append({"margin_pp":margin,"admissible":len(ad),"coverage_candidates":len(co),"finalists":len(fi),"unique_choice":ch,"finalist_ids":fi})
    qcomp=rule_pick(qrows,limit,0) if qrows else (None,[],[],[])
    # Nondominance of finite stored representatives, explicitly NOT full RPM.
    valid=[r for r in summary if r['feasible'] and r['upper_coverage_pct'] is not None]; nd=[]; tol=1e-10
    for r in valid:
        if not any(t['nominal_loss_pct']<=r['nominal_loss_pct']+tol and t['upper_coverage_pct']>=r['upper_coverage_pct']-tol and
                   (t['nominal_loss_pct']<r['nominal_loss_pct']-tol or t['upper_coverage_pct']>r['upper_coverage_pct']+tol) for t in valid):nd.append(r['id'])
    rpm=None
    if "rpm_benchmark_deltas" in v:
        from ita_pb_rpm import benchmark
        req("S1" not in X,"Reserved S1 reference ID in RPM challenge")
        rpm=benchmark(m,{"S1":anchor,**X},v["rpm_benchmark_deltas"],eps,guard,cached)
        if "rpm_exact_slice_size" in v:
            from ita_pb_rpm import exact_slice
            rpm["exact_conditional_slice"]=cached("PB13_RPM_exact_slice_v1",lambda:exact_slice(m,anchor,targeted,v["rpm_exact_slice_size"],v["rpm_benchmark_deltas"],eps,guard,scs,C,mask,cat))
    # For exact audit, retain the primary portfolios themselves, so the status
    # orientation and each witness can be independently checked from exports.
    detail={"rounds":rr,"project_details":project,"scenarios":summary,"equity_by_scenario":eqs,
            "policy_map":{k:x.astype(int).tolist() for k,x in X.items()},
            "certification":"Finite policy-specific envelopes with conservative numerical bounds; no stochastic or full-RPM claim. Unresolved/boundary statuses are NOT certified.",
            "v13":{"reference_value":Z,"reference_selected_ids":m.ids[anchor].tolist(),"reference_primary":base,
                   "canonical":canon,"primary_portfolios":primaries,"S1_certificates":s1cert,"scenario_certificates":certs,"scenario_certificate_summaries":summaries,
                   "family_certificates":fc,"family_membership_states":family_states,
                   "primary_choice":choice,"rule_all_representatives_canonical":all(c["tertiary_complete"] for c in canon.values()),"output_witness":endpoint,"choice_finalists":finalists,
                   "rule_families":fam,"rule_admissible":eligible,"rule_coverage_ties":coverage_ties,"coverage_margin_sensitivity":margins_rows,
                   "row_permutation_checks":permutation_rows,"numeric_metric_bounds":bounds,"direct_checks":directs,"direct_check_summary":direct_summary,"finite_nondominated_representatives":nd,"rpm_global_dominance_challenge":rpm,"full_rpm_executed":False,
                   "Q_reference_primary":qbase,"Q_scenarios":qrows,"Q_policy_map":qmap,"Q_canonical":qcanon,
                   "Q_unique_choice_under_nominal_ceiling":qcomp[0],"Q_finalists_under_nominal_ceiling":qcomp[3],
                   "settings":{k:v[k] for k in v if k not in ("reference_selected_ids","direct_target_ids")}}}
    return X[endpoint],detail
