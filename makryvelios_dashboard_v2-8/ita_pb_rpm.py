"""Global RPM-style dominance challenge for PB representatives.

Fixed project scores, a common nominal feasible set and a transparent convex
weight uncertainty set. It tests *each supplied representative* against the
entire feasible set, not just against the solved policy grid. No claim to
enumerate all nondominated portfolios or establish full RPM core indices.
"""
from __future__ import annotations
import numpy as np
from ita_pb_v13 import req, number, bitvec, portfolio_feasible, ledger_call, row, upper

def vertices(m,delta):
    delta=number(delta,'RPM sensitivity delta',0,1)
    if delta==0:return np.asarray(m.s,float)[None,:]
    return (1-delta)*np.asarray(m.s,float)[None,:]+delta*np.asarray(m.S,float).T

def challenge(m,x,V,eps,guard):
    x=bitvec(x,m.n)
    V=np.asarray(V,float)
    req(V.ndim==2 and V.shape[1]==m.n and len(V)>0 and np.isfinite(V).all(),'Invalid RPM vertex scores')
    req(portfolio_feasible(m,x,[]),'RPM reference violates common nominal feasibility')
    v=V@x
    # W is the convex hull of these vertices. Any exact dominator lies
    # inside this outward-rounded relaxation.
    extra=[row(a,float(b-guard),np.inf) for a,b in zip(V,v)]
    diagnostics=[]
    def solve(obj,label):
        y,log,status=ledger_call(m,obj,extra,partial=True)
        if status!='verified': 
            diagnostics.append({'objective':label,'status':status,'upper_gain':None})
            return None,None
        z=float(obj@y); b=upper(log)
        req(b is None or b+guard>=z,'RPM upper bound below verified primal')
        gain=V@y-v
        diagnostics.append({'objective':label,'status':status,'upper_gain':None if b is None else float(b+guard-obj@x),
                            'min_witness_gain':float(gain.min()),'max_witness_gain':float(gain.max())})
        # Inner witness: no measured deterioration beyond the small numerical
        # validation allowance, and improvement separated from epsilon.
        if float(gain.min())>=-guard/8 and float(gain.max())>eps+guard:
            return {'status':'dominance_witness','min_gain':float(gain.min()),'max_gain':float(gain.max()),
                    'witness_bits':''.join('1' if t else '0' for t in y),'solver_diagnostics':diagnostics},b
        return None,b
    # An average objective usually finds a dominator with just one solve.
    avg=V.mean(axis=0)
    w,b=solve(avg,'mean_vertex_value')
    if w:return w
    # If all vertex differences are nonnegative and one is > eps, the
    # average difference must exceed eps / number of vertices.
    if b is not None and b+guard-float(avg@x)<eps/len(V):
        return {'status':'no_epsilon_dominator_certified','min_gain':None,'max_gain':None,
                'witness_bits':None,'solver_diagnostics':diagnostics}
    # Otherwise test each vertex separately with a verified global bound.
    all_certified=True
    for j,obj in enumerate(V):
        # If only one vertex, average already tested it.
        if len(V)==1:
            bj=b
        else:
            w,bj=solve(obj,f'vertex_{j+1}')
            if w:return w
        if bj is None or bj+guard-float(obj@x)>=eps:
            all_certified=False
    return {'status':'no_epsilon_dominator_certified' if all_certified else 'unresolved',
            'min_gain':None,'max_gain':None,'witness_bits':None,'solver_diagnostics':diagnostics}

def benchmark(m,portfolios,deltas,eps,guard,cached):
    req(isinstance(deltas,list) and 1<=len(deltas)<=10 and len(set(deltas))==len(deltas) and 0 in deltas,
        'RPM grid must explicitly include nominal delta=0')
    deltas=[number(d,'RPM sensitivity delta',0,1) for d in deltas]
    aliases={}; vectors={}
    for name,p in portfolios.items():
        p=bitvec(p,m.n)
        b=''.join('1' if t else '0' for t in p)
        aliases.setdefault(b,[]).append(name);vectors[b]=p
    aggregate=[];private=[];summary=[]
    for di,d in enumerate(deltas):
        V=vertices(m,d)
        counts={'dominance_witness':0,'no_epsilon_dominator_certified':0,'unresolved':0}
        for pi,b in enumerate(aliases):
            r=cached(f'PB13_RPM_{di:02d}_{pi:03d}',lambda:challenge(m,vectors[b],V,eps,guard))
            req(r['status'] in counts,'Unknown RPM challenge status')
            counts[r['status']]+=1
            q={'delta':d,'representatives':';'.join(aliases[b]),'number_aliases':len(aliases[b]),
               'vertices':len(V),'status':r['status'],'min_gain':r['min_gain'],'max_gain':r['max_gain'],
               'objective_checks':len(r['solver_diagnostics'])}
            aggregate.append(q);private.append({**q,'reference_bits':b,**r})
        summary.append({'delta':d,'unique_representatives':len(aliases),**counts})
    return {'scope':'Global numerical dominance challenges against common nominal feasible space; fixed scores and artificial nested weight sets. No full RPM nondominated-set enumeration or core index.',
            'deltas':deltas,'epsilon':eps,'guard':guard,'aggregate':aggregate,'summary':summary,'private_witnesses':private}

def select_slice(m,anchor,targeted,size):
    """Prespecified hash-ranked within-call pairs, no outcome-based selection.
    Outside the chosen projects, fix decisions to the original S1 reference.
    """
    import hashlib
    req(type(size) is int and 2<=size<=12 and size%2==0,'RPM exact slice size must be an even 2..12')
    target=set(targeted);anchor=bitvec(anchor,m.n)
    rank=lambda s:hashlib.sha256(('PB13_RPM_slice_v1:'+str(s)).encode()).hexdigest()
    pools=[]
    for c in sorted(range(m.nc),key=lambda j:rank(m.call[j])):
        ids=[int(i) for i in np.flatnonzero((m.cidx==c)&m.el) if str(m.ids[i]) in target]
        inc=sorted((i for i in ids if anchor[i]),key=lambda i:rank(m.ids[i]))
        out=sorted((i for i in ids if not anchor[i]),key=lambda i:rank(m.ids[i]))
        if inc and out:pools.append(list(zip(inc,out)))
    chosen=[]
    for k in range(max([len(p) for p in pools],default=0)):
        for p in pools:
            if k<len(p):
                chosen+=list(p[k])
                if len(chosen)>=size:return chosen
    return chosen

def slice_assignments(m,anchor,idx):
    # Enumerate exactly every binary assignment on the selected dimensions.
    import itertools
    A=np.asarray(list(itertools.product((0,1),repeat=len(idx))),dtype=bool)
    fixed=bitvec(anchor,m.n).copy(); fixed[idx]=False
    req(not (fixed&~m.el).any() and np.asarray(m.el)[idx].all(),'Invalid RPM slice eligibility')
    def keep(P,mat,lo,hi):
        val=np.asarray(mat@fixed)[:,None]+np.asarray(mat[:,idx]@P.T)
        return ((val>=np.broadcast_to(lo,(val.shape[0],))[:,None]-1e-7)&
                (val<=np.broadcast_to(hi,(val.shape[0],))[:,None]+1e-7)).all(axis=0)
    P=A[keep(A,m.A,-np.inf,m.hi)]
    req(len(P)>0 and np.any((P==np.asarray(anchor)[idx]).all(1)),'Frozen anchor not in exact slice')
    return P,fixed,keep

def nondominated_slice(P,V,eps,guard):
    """Inner/outer numerical nondominated sets; no pair sampling or solver.
    V includes only free-coordinate criterion values; fixed values cancel.
    """
    values=np.asarray(P,dtype=float)@V.T
    known_dominated=np.zeros(len(P),bool);possible_dominated=np.zeros(len(P),bool)
    for start in range(0,len(P),128):
        gain=values[None,:,:]-values[start:start+128,None,:]
        lo=gain.min(axis=2);hi=gain.max(axis=2)
        known_dominated[start:start+128]=((lo>=-guard/8)&(hi>eps+guard)).any(axis=1)
        possible_dominated[start:start+128]=((lo>=-guard)&(hi>eps-guard)).any(axis=1)
    inner=~possible_dominated;outer=~known_dominated
    req(np.all(~inner|outer) and np.any(outer),'RPM numerical set reconciliation failed')
    return inner,outer

def slice_status(P,inner,outer):
    must=P[outer].all(axis=0); never=(~P[outer]).all(axis=0)
    both=(P[inner].any(axis=0)&(~P[inner]).any(axis=0)) if inner.any() else np.zeros(P.shape[1],bool)
    return np.where(must,'core',np.where(never,'exterior',np.where(both,'borderline','unresolved')))

def exact_slice(m,anchor,targeted,size,deltas,eps,guard,scenarios,C,mask,cat):
    idx=select_slice(m,anchor,targeted,size)
    if not idx:return {'status':'not_computable_no_balanced_target_pairs','aggregate':[],'private':None}
    P,fixed,keep=slice_assignments(m,anchor,idx)
    # Policy-specific near-optimal sets within the same common assignment space.
    states=[];prows=[]
    for s in scenarios:
        mm=(cat==s['category']) if s['kind']=='catshare' else mask
        ex=m.policy(s['kind'],mm,s['q'])
        ok=np.ones(len(P),bool)
        for mat,lo,hi in ex:ok &= keep(P,mat,lo,hi)
        F=P[ok]
        if not len(F):
            prows.append({'id':s['id'],'feasible':False,'feasible_portfolios':0});continue
        obj=m.s*(1+s['lambda']*(C-C.mean())/10)
        values=F@obj[idx]; z=float(values.max())
        inner=values>=z-eps+guard;outer=values>=z-eps-guard
        statuses=slice_status(F,inner,outer)
        states.append(statuses);prows.append({'id':s['id'],'feasible':True,'feasible_portfolios':len(F),
                    'inner_near_optima':int(inner.sum()),'outer_near_optima':int(outer.sum()),'private_membership':statuses.tolist()})
    req(states,'No feasible policies in the restricted comparator')
    A=np.array(states)
    fi=(A=='core').all(0);fo=(A=='exterior').all(0);sw=(A=='core').any(0)&(A=='exterior').any(0)
    un=(A=='unresolved').any(0)&~(fi|fo|sw)
    pb=np.where(fi,'fixed_in_all',np.where(fo,'fixed_out_all',np.where(sw,'forced_policy_switch',np.where(un,'unresolved','other_nonfixed'))))
    aggregate=[];private=[]
    for d in deltas:
        inner,outer=nondominated_slice(P,vertices(m,d)[:,idx],eps,guard)
        status=slice_status(P,inner,outer)
        complete=bool(np.array_equal(inner,outer))
        exact_ci=P[outer].mean(axis=0).tolist() if complete else None
        aggregate.append({'delta':d,'slice_size':len(idx),'common_feasible_portfolios':len(P),
                          'policy_scenarios_feasible':len(states),'policy_scenarios_total':len(scenarios),
                          'rpm_inner_nondominated':int(inner.sum()),'rpm_outer_nondominated':int(outer.sum()),
                          'rpm_numerical_set_agreement':complete,
                          **{f'rpm_{k}':int((status==k).sum()) for k in ('core','exterior','borderline','unresolved')},
                          **{f'pb_{k}':int((pb==k).sum()) for k in ('fixed_in_all','fixed_out_all','forced_policy_switch','other_nonfixed','unresolved')},
                          'consistent_fixed_in':int(((status=='core')&(pb=='fixed_in_all')).sum()),
                          'consistent_fixed_out':int(((status=='exterior')&(pb=='fixed_out_all')).sum()),
                          'rpm_borderline_and_pb_forced_switch':int(((status=='borderline')&(pb=='forced_policy_switch')).sum())})
        private.append({'delta':d,'rpm_membership':status.tolist(),'rpm_core_index_if_sets_agree':exact_ci,
                        'inner_nd_assignments':P[inner].astype(int).tolist(),'outer_nd_assignments':P[outer].astype(int).tolist()})
    return {'status':'conditional_enumeration_complete','scope':'All feasible assignments in a prespecified balanced at-most-12-project neighborhood with all other decisions held at S1. Not whole-program RPM.',
            'aggregate':aggregate,'private':{'project_ids':m.ids[idx].tolist(),'anchor_bits':np.asarray(anchor)[idx].astype(int).tolist(),
                                              'pb_membership':pb.tolist(),'policy_details':prows,'rpm_details':private}}
