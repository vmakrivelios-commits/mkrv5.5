"""Explicit-input ITA research components; never silently generate empirical data.
Adapted from the supplied 14.12 revision-v2 research protocol. See coverage register.
All optimisation uses SciPy/HiGHS; a time limit or nonzero solver gap blocks the result.
"""
from __future__ import annotations
import itertools, math, hashlib
import ita_rc4 as ext
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, vstack, hstack, diags, eye
from scipy.stats import norm
from ita_certification import equity, holdout_certificate

REGISTRY={
 'PB':('ITA-PB','component','Nested policy portfolios; finite policy maps and observed flips'),
 'H':('Hybrid ITA / ITA-RW','component','Crossed score/weight design, alternative errors and split-half diagnostics; full independent reproduction pending'),
 'V1':('ITA-MO','component','Augmented epsilon grid; optional payoff and multi-resolution front'),
 'V2':('ITA-Inv','component','Global and optional fixed-other-call local score radii, cost-reduction grid and threshold rounds; full stratified protocol validation pending'),
 'V3':('ITA-B','component','Explicit nested budget scenarios; sampled-round freezing and optional paired proportional comparison'),
 'V4':('ITA-Stage','component','Expected-cost stage option MILP and three-state nested families; optional paired realised-score recourse'),
 'V5':('ITA-Eval','component','Explicit assessment replicates, equal-budget panel comparators and false-freeze checks; optional replicate summaries'),
 'V6':('ITA-CP','component','Supplied independent calibration/test predictions, conformal p-values and BH; optional model fit and holdout FDP summaries; assumptions review pending'),
 'V7':('ITA-Vote','component','Group optima, utilitarian, max-min and optional respondent bootstrap with consensus fixing; independent validation pending'),
 'V8':('ITA-Risk','component','Mean lower-tail CVaR under supplied joint value scenarios; optional correlated simulation and nested scenarios; calibration pending'),
 'V9':('ITA-Strat','component','Explicit manipulation and audit remedies; nested scenarios and replicated equal-count comparisons'),
 'V10':('ITA-Bundle','component','Synergy/dependency MILP, optional capped credits, nested scenarios and independent ablation; protocol validation pending'),
 'S1':('MCDA-IP','implemented','Nominal score optimisation; optional permutation verification'),
 'S2':('WSM ranking','implemented','Nominal ranked greedy with call budgets and caps'),
 'S3':('FIFO','implemented','Actual supplied arrival timestamps; explicitly no quality floor'),
 'S4':('TOPSIS ranking','implemented','Vector-normalised weighted benefit criteria, greedy budget allocation'),
 'S5':('AHP-IP','implemented','Externally validated AHP weights, nominal eligibility'),
 'S6':('Monte Carlo-IP','implemented','Greedy selection by first-round selection frequency then nominal score'),
 'S7':('Robust IP','implemented','Bertsimas-Sim score uncertainty'),
 'S8':('Classical ITA','component','Score-only rounds; reference final nominal decision; additional stability diagnostics pending'),
 'S9':('ITA II','component','Weight-only rounds; reference final nominal decision; additional stability diagnostics pending'),
 'S10':('Full committee assessment','implemented','Supplied full committee scores, not reconstructed truth'),
}

def need(ok,msg):
    if not ok: raise ValueError(msg)

def num(v, name, lo=None, hi=None):
    need(type(v) in (float,int) and math.isfinite(v),f'{name}: finite number required'); need((lo is None or v>=lo) and (hi is None or v<=hi),f'{name}: out of range'); return float(v)

def arr(v,shape,name,lo=None,hi=None):
    a=np.asarray(v,dtype=float); need(a.shape==shape and np.isfinite(a).all(),f'{name}: invalid shape or missing/nonfinite value'); need((lo is None or (a>=lo).all()) and (hi is None or (a<=hi).all()),f'{name}: out of range'); return a

def weights(v,k):
    a=arr(v,(k,),'weights',0,1); need(abs(a.sum()-1)<1e-8,'Weights must sum to 1; no silent normalisation'); return a

class Model:
    def __init__(self,f,config):
        required={'id','call','beneficiary','cost','criteria','eligible','weights','budgets','caps','score_floor','time_limit','max_solves','evidence_mode','approval_note'}
        need(set(config)==required,'Common mapping must contain exactly: '+', '.join(sorted(required)))
        self.cfg=config; self.mode=config['evidence_mode']; need(self.mode in ('reconstructed','observed','assumption_based','synthetic_fixture'),'Declare evidence mode'); need(isinstance(config['approval_note'],str) and config['approval_note'].strip(),'Document scope, eligibility, caps, weight provenance and unresolved issues')
        roles=[config[k] for k in ('id','call','beneficiary','cost','eligible')]+config['criteria']; need(len(set(roles))==len(roles) and len(config['criteria'])>=2 and all(r in f for r in roles),'Invalid/overlapping input mappings'); need(not f[roles].isna().any().any(),'Missing input; resolve before optimisation')
        self.f=f.reset_index(drop=True); self.ids=self.f[config['id']].astype(str).to_numpy(); self.n=len(f); self.k=len(config['criteria']); need(self.n>0 and len(set(self.ids))==self.n and all(x.strip() for x in self.ids),'Unique nonempty project IDs required')
        self.S=arr(self.f[config['criteria']],(self.n,self.k),'criteria',0,10); self.w=weights(config['weights'],self.k); self.s=self.S@self.w; self.floor=num(config['score_floor'],'quality floor',0,10)
        self.cost=arr(self.f[config['cost']],(self.n,),'cost',0); need((self.cost>0).all(),'Positive project costs required'); self.cost=self.cost/1e6 # currency scaling for numerical stability
        self.hard=arr(self.f[config['eligible']],(self.n,),'eligibility',0,1); need(np.isin(self.hard,[0,1]).all(),'Explicit 0/1 eligibility required'); self.hard=self.hard.astype(bool); self.el=self.hard&(self.s>=self.floor)
        self.call,self.cidx=np.unique(self.f[config['call']].astype(str),return_inverse=True); self.ben,self.bidx=np.unique(self.f[config['beneficiary']].astype(str),return_inverse=True); self.nc=len(self.call); self.nb=len(self.ben)
        need(all(x.strip() for x in self.call) and all(x.strip() for x in self.ben),'Blank group identity'); self.B=self.limits(config['budgets'],self.call,'call budgets'); self.C=self.limits(config['caps'],self.ben,'beneficiary caps')
        self.A=self.matrix(self.cost,self.cidx,self.bidx); self.hi=np.r_[self.B,self.C]; self.time=num(config['time_limit'],'solver seconds',.01); need(type(config['max_solves']) is int and config['max_solves']>0,'Explicit positive max_solves required'); self.max_solves=config['max_solves']; self.logs=[]
    def limits(self,d,keys,name):
        need(isinstance(d,dict) and set(d)==set(keys),f'{name}: exact coverage required; missing {set(keys)-set(d)}, unknown {set(d)-set(keys)}'); return np.array([num(d[k],name,0) for k in keys])/1e6
    def matrix(self,cost,ci,bi):
        return csr_matrix((np.r_[cost,cost],(np.r_[ci,self.nc+bi],np.tile(np.arange(len(cost)),2))),shape=(self.nc+self.nb,len(cost)))
    def optimize(self,c,elig=None,extra=(),aux=0,aux_upper=None,aux_integer=None,A=None,hi=None,force=None,allow_infeasible=False):
        need(len(self.logs)<self.max_solves,'Approved solver-call budget exhausted; no silent truncation'); c=np.asarray(c,float); need(c.shape==(self.n+aux,) and np.isfinite(c).all(),'Invalid objective'); elig=self.el if elig is None else elig; A=self.A if A is None else A; hi=self.hi if hi is None else hi
        if aux and A.shape[1]==self.n:A=hstack([A,csr_matrix((A.shape[0],aux))]).tocsr()
        lb=np.zeros(self.n+aux); ub=np.r_[np.asarray(elig,dtype=float),np.full(aux,np.inf) if aux_upper is None else aux_upper]; ints=np.r_[np.ones(self.n),np.zeros(aux) if aux_integer is None else aux_integer]
        if force:
            for i,val in force.items():
                if val and not elig[i]:
                    if allow_infeasible:return None
                    raise ValueError('Forced ineligible project')
                lb[i]=ub[i]=val
        rows=[A]; lows=[np.full(A.shape[0],-np.inf)]; highs=[hi]
        for r,l,h in extra:
            r=csr_matrix(r); rows.append(r); lows.append(np.broadcast_to(l,(r.shape[0],))); highs.append(np.broadcast_to(h,(r.shape[0],)))
        M=vstack(rows).tocsr(); L=np.concatenate(lows); U=np.concatenate(highs)
        res=milp(-c,integrality=ints,bounds=Bounds(lb,ub),constraints=LinearConstraint(M,L,U),options={'mip_rel_gap':0.,'time_limit':self.time})
        gap=getattr(res,'mip_gap',None); rec={'solve':len(self.logs)+1,'status':int(res.status),'gap':None if gap is None else float(gap),'dual_bound':None if getattr(res,'mip_dual_bound',None) is None else float(-res.mip_dual_bound),'objective':None if res.fun is None else float(-res.fun),'message':str(res.message)}; self.logs.append(rec)
        if res.status==2 and allow_infeasible:return None
        need(res.status==0 and res.x is not None and (gap is None or gap<=1e-8),'Solver not verified optimal: '+str(res.message))
        x=res.x.copy(); x[ints==1]=np.rint(x[ints==1]); y=M@x; need(np.all(y>=L-1e-7) and np.all(y<=U+1e-7) and np.all(x>=lb-1e-7) and np.all(x<=ub+1e-7),'Independent feasibility check failed'); return x
    def solve(self,c=None,elig=None,**kw):
        x=self.optimize(self.s if c is None else c,elig,**kw); return None if x is None else x[:self.n].astype(bool)
    def greedy(self,score,elig=None,secondary=None):
        e=self.el if elig is None else elig; order=np.lexsort((self.ids,-np.asarray(secondary if secondary is not None else score),-np.asarray(score))); B=self.B.copy(); C=self.C.copy(); x=np.zeros(self.n,bool)
        for i in order:
            ci,bi,c=self.cidx[i],self.bidx[i],self.cost[i]
            if e[i] and c<=min(B[ci],C[bi])+1e-9:x[i]=True;B[ci]-=c;C[bi]-=c
        return x
    def metrics(self,x):
        cost=self.cost*x; return {'selected':int(x.sum()),'cost_eur':float(cost.sum()*1e6),'nominal_utility':float(self.s@x),'nominal_feasible':bool(np.all(self.A@x<=self.hi+1e-7)),'nominal_quality_failures':int((x&~self.el).sum()),'beneficiaries':int(len(set(self.ben[self.bidx[x]])))}
    def col(self,name,lo=None,hi=None):
        need(name in self.f,'Missing supplied column '+str(name));return arr(self.f[name],(self.n,),name,lo,hi)
    def policy(self,kind,mask,q):
        q=num(q,'policy fraction',0,1); b=self.cost; C=self.cidx
        if kind=='none':return []
        if kind=='abs':
            mat=csr_matrix((b*mask,(C,np.arange(self.n))),shape=(self.nc,self.n)); demand=np.bincount(C,weights=b*self.el,minlength=self.nc);return [(mat,q*np.minimum(self.B,demand),np.inf)]
        if kind=='ratio':v=b*(mask-q)
        elif kind=='count':v=mask-q
        elif kind=='catshare':return [(csr_matrix((b*(mask-q))[None,:]),0,np.inf)]
        else:raise ValueError('Unknown policy')
        return [(csr_matrix((v,(C,np.arange(self.n))),shape=(self.nc,self.n)),0,np.inf)]

def nested(m,scenarios,families,final):
    need(isinstance(families,list) and len(families)>0 and all(isinstance(a,list) and len(a)>0 and len(set(a))==len(a) for a in families),'Nonempty distinct scenario families required')
    need(set(families[0])==set(scenarios) and all(set(b)<=set(a) for a,b in zip(families,families[1:])) and families[-1]==[final],'Families must be nested, cover every feasible scenario, end with approved final scenario')
    rnd=np.zeros(m.n,int); rows=[]; pr={}
    for r,F in enumerate(families,1):
        X=np.array([scenarios[i] for i in F]); pi=X.mean(0); stable=(pi==0)|(pi==1); rnd[(rnd==0)&stable]=r; pr[f'round_{r}_selection_frequency']=pi; rows.append({'round':r,'scenarios':len(F),'green':int((pi==1).sum()),'red':int((pi==0).sum()),'gray':int((~stable).sum())})
    return scenarios[final],{'rounds':rows,'project_details':{'decision_round':rnd.tolist(),**{k:v.tolist() for k,v in pr.items()}},'certification':'Finite solved scenario family only; no all-optima or statistical claim'}

def shared_uniform(rng,shape,rho):
    # Gaussian copula calibrated for uniform Pearson correlation.
    from scipy.special import ndtr
    r=2*np.sin(np.pi*rho/6)
    z=np.sqrt(r)*rng.standard_normal((*shape[:2],1))+np.sqrt(max(0,1-r))*rng.standard_normal(shape)
    return 2*ndtr(z)-1

def crossed(m,p,mode):
    delta=p['score_halfwidths']; fs=p['weight_mixes']; T=p['draws']; seed=p['seed']; need(type(T) is int and T>0 and type(seed) is int and 0<=seed<2**32,'Explicit draws/seed required'); need(len(delta)==len(fs)>=2 and delta[-1]==0 and fs[-1]==1 and all(a>=b for a,b in zip(delta,delta[1:])) and all(a<=b for a,b in zip(fs,fs[1:])),'Require nested narrowing ending at nominal scores/weights'); need(m.mode in ('assumption_based','synthetic_fixture'),'Score/weight perturbations require assumption_based or synthetic_fixture label'); need(T*m.n*(m.k-1)<=p['max_random_cells'],'Approved random-cell budget exceeded')
    rng=np.random.default_rng(seed); shape=(T,m.n,m.k-1); dist=p.get('error_distribution','uniform');need(dist in ('uniform','triangular','truncated_normal','correlated_uniform'),'Unknown approved score-error distribution')
    if dist=='uniform':U=rng.uniform(-1,1,shape)
    elif dist=='triangular':U=rng.triangular(-1,0,1,shape)
    elif dist=='truncated_normal':
        from scipy.stats import truncnorm
        sd=num(p.get('error_sd'),'error sd',1e-6,10);U=truncnorm.rvs(-1/sd,1/sd,scale=sd,size=shape,random_state=rng)
    else:
        rho=num(p.get('error_correlation'),'shared evaluator error weight',0,1);U=shared_uniform(rng,shape,rho)
    V=np.eye(m.k) if p['weight_vectors']=='vertices' else np.array([weights(w,m.k) for w in p['weight_vectors']]); need(V.ndim==2 and len(V)>0,'Weight vectors required'); details={}; rounds=[]; prev=None
    freeze=p.get('freeze_unanimous',False)
    need(type(freeze)==bool and (not freeze or mode in ('S8','S9')),'Freezing restricted to classical scenarios')
    fixed={};first_round=np.zeros(m.n,int)
    for r,(d,f) in enumerate(zip(delta,fs),1):
        d=num(d,'score halfwidth',0,10); f=num(f,'weight mix',0,1); W=m.w[None,:] if mode=='S8' else V*(1-f)+m.w*f; W=m.w[None,:] if f==1 else W; Tr=1 if mode=='S9' or d==0 else T; X=np.empty((Tr,len(W),m.n),bool)
        for t in range(Tr):
            S=m.S.copy()
            if mode!='S9':S[:,1:]=np.clip(S[:,1:]+d*U[t],0,10)
            for j,w in enumerate(W):
                s=S@w; X[t,j]=m.solve(s,m.hard&(s>=m.floor),force=fixed)
        pi=X.mean((0,1)); var=X.reshape(-1,m.n).var(0); vs=X.mean(1).var(0); vw=X.mean(0).var(0); vi=np.maximum(var-vs-vw,0); details[f'r{r}_frequency']=pi.tolist();
        for name,val in [('score',vs),('weight',vw),('interaction',vi)]:details[f'r{r}_{name}_share']=np.divide(val,var,out=np.full(m.n,np.nan),where=var>0).tolist()
        if freeze:
            for i in np.flatnonzero((pi==1)|(pi==0)):
                if int(i) not in fixed:first_round[i]=r
                fixed[int(i)]=int(pi[i])
            details['first_fixed_round']=first_round.tolist()
        if r==1:first=pi
        def aggregate_shares(Y):
            v=Y.reshape(-1,m.n).var(0);mask=v>0
            if not mask.any():return None
            a=Y.mean(1).var(0);b=Y.mean(0).var(0);return [float((z[mask]/v[mask]).mean()) for z in (a,b,np.maximum(v-a-b,0))]
        if r==1:split={'full':aggregate_shares(X),'first_half':aggregate_shares(X[:Tr//2]) if Tr>=2 else None,'second_half':aggregate_shares(X[Tr//2:]) if Tr>=2 else None} 
        rounds.append({'round':r,'scenarios':int(Tr*len(W)),'green':int((pi==1).sum()),'red':int((pi==0).sum()),'gray':int(((pi>0)&(pi<1)).sum()),'changed_labels':None if prev is None else int((prev!=np.where(pi==1,1,np.where(pi==0,0,-1))).sum())});prev=np.where(pi==1,1,np.where(pi==0,0,-1))
    return X[0,0],{'rounds':rounds,'project_details':details,'first_probability':first.tolist(),'error_distribution':dist,'split_half_variance_shares':split,'certification':'Provisional sample unanimity with freezing' if freeze else 'Provisional sample frequencies, no freezing or iid guarantee across crossed cells'}

def run_one(m,key,p,subcache=None):
    need(key in REGISTRY and REGISTRY[key][1]!='blocked',REGISTRY.get(key,('','','Unknown method'))[2]); need(isinstance(p,dict),'Method parameters must be object'); before=len(m.logs); d={}; x=None
    if key=='V3' and 'budget_rounds' in p:
        need(set(p)=={'budget_rounds','seed','draws'},'Invalid sampled budget settings')
        x,d=ext.budgets(m,p)
    elif key=='V4' and 'base' in p:
        need(set(p)=={'base','recycle','realised_score_columns','independent'},'Invalid recourse settings')
        x,d=ext.stage(m,p,run_one)
    elif key=='V6' and 'training' in p:
        x,d=ext.train(m,p,run_one)
    elif key=='V1' and 'grid_sizes' in p:
        need(set(p)=={'grid_sizes','choose','need_column','need_threshold','risk_column','benefit_floor','augmentation'},'Invalid front specification')
        x,d=ext.front(m,p)
    elif key in ('V5','V6','V9') and 'replicates' in p:
        need(set(p)=={'replicates','independent','final_index'} and type(p['independent'])==bool,'Explicit replication design required')
        x,d=ext.repeat(m,key,p,run_one)
    elif key in ('V4','V8','V9','V10') and set(p)=={'scenarios','families','final'}:
        X={}; states={}; info={}; need(isinstance(p['scenarios'],list) and p['scenarios'],'Nonempty explicit scenario list required')
        for sc in p['scenarios']:
            need(set(sc)=={'id','params'} and sc['id'] not in X and 'scenarios' not in sc['params'],'Invalid or duplicate scenario'); r=run_one(m,key,sc['params']); X[sc['id']]=np.asarray(r['selected'],bool);info[sc['id']]=r['details'];states[sc['id']]=np.array(r['details']['project_details']['state'] if key=='V4' else r['selected'])
        x,d=nested(m,X,p['families'],p['final']); d['scenario_diagnostics']=info; first=np.zeros(m.n,int); rows=[]
        for j,F in enumerate(p['families'],1):
            mat=np.stack([states[i] for i in F]); stable=(mat==mat[0]).all(0); first[(first==0)&stable]=j;rows.append({'round':j,'scenarios':len(F),'stable_full':int((stable&(mat[0]==1)).sum()),'stable_stage':int((stable&(mat[0]==2)).sum()),'stable_rejected':int((stable&(mat[0]==0)).sum()),'unresolved':int((~stable).sum())})
        d['state_rounds']=rows; d['project_details']['state_decision_round']=first.tolist(); d['project_details']['final_state']=states[p['final']].tolist();d['certification']='Finite supplied family, selected optima only; no all-optima certificate or realised multi-stage funding guarantee.'
        if key=='V4': d['project_details']['stage_option']=(states[p['final']]==2).tolist()
        if key=='V10':
            base=m.solve();d['ablation_independent']=m.metrics(base);d['changed_vs_independent']=int((base!=x).sum()); d['scenario_pair_diagnostics']={k:v['pairs'] for k,v in info.items()}
    elif key=='S1':
        need(not p or {'permutation_repeats','seed','objective_tolerance'}<=set(p)<={'permutation_repeats','seed','objective_tolerance','alternative_optima_project_ids'},'S1 requires empty params or explicit permutation QA');x=m.solve()
        if p:
            R=p['permutation_repeats'];seed=p['seed'];tol=num(p['objective_tolerance'],'objective tolerance',1e-12);need(type(R) is int and R>=2 and type(seed) is int and 0<=seed<2**32 and R-1<=m.max_solves-len(m.logs),'Permutation verification exceeds approved resource budget');rng=np.random.default_rng(seed); X=[x];obj=[float(m.s@x)]
            for _ in range(R-1):
                order=rng.permutation(m.n);z=Model(m.f.iloc[order],m.cfg);y=z.solve();v=np.zeros(m.n,bool);v[order]=y;X.append(v);obj.append(float(m.s@v));m.logs.append({**z.logs[-1],'solve':len(m.logs)+1})
            spread=max(obj)-min(obj);need(spread<=tol,'Independent permutation objectives disagree beyond approved tolerance; no verified S1 result');disputed=(np.stack(X)!=x).any(0);d={'permutation_repeats':R,'objective_spread':spread,'objective_tolerance':tol,'decision_noise_projects':int(disputed.sum()),'project_details':{'permutation_disputed':disputed.tolist()},'certification':'Objective repeat agreement; does not certify unique portfolio or all-optima stability'}
            if 'alternative_optima_project_ids' in p:
                targets=p['alternative_optima_project_ids']; targets=m.ids[disputed].tolist() if targets=='disputed' else m.ids.tolist() if targets=='all' else targets
                need(isinstance(targets,list) and len(targets)==len(set(targets)) and set(targets)<=set(m.ids),'Explicit unique project IDs or disputed required');need(len(targets)<=m.max_solves-len(m.logs),'Alternative-optima checks exceed approved solve budget');lookup={v:i for i,v in enumerate(m.ids)};checks=[];Z=float(m.s@x)
                for pid in targets:
                    i=lookup[pid];alt=m.solve(force={i:int(not x[i])},allow_infeasible=True);gap=None if alt is None else Z-float(m.s@alt);need(gap is None or gap>=-tol,'Forced alternative improves verified nominal objective');checks.append({'project_id':pid,'reference_selected':bool(x[i]),'opposite_feasible':alt is not None,'objective_loss':gap,'classification':'opposite_infeasible' if alt is None else ('alternative_within_tolerance' if gap<=tol else 'opposite_worse_than_tolerance')})
                d['all_projects_checked']=len(checks)==m.n
                d['switchable_ids']=[a['project_id'] for a in checks if a['classification']=='alternative_within_tolerance']
                d['alternative_optima_checks']=checks;d['certification']='Finite target-specific forced-opposite tests under fixed model and numerical tolerance; no blanket all-optima or scenario guarantee.'
    elif key=='S2':need(not p,'S2 has no method parameters'); x=m.greedy(m.s)
    elif key=='S3':
        need(set(p)=={'timestamp_column','tie_order'},'FIFO requires timestamp_column and approved tie_order column'); ts=pd.to_datetime(m.f[p['timestamp_column']],errors='raise',utc=True); need(ts.notna().all(),'Missing timestamps'); tie=m.col(p['tie_order']); need(not pd.DataFrame({'t':ts,'tie':tie}).duplicated().any(),'FIFO equal timestamps require unique approved tie order'); order=np.lexsort((tie,ts.astype('int64').to_numpy())); ranks=np.empty(m.n); ranks[order]=-np.arange(m.n); x=m.greedy(ranks,m.hard)
    elif key=='S4':
        need(not p,'S4 has no method parameters'); den=np.linalg.norm(m.S,axis=0); V=np.divide(m.S,den,out=np.zeros_like(m.S),where=den>0)*m.w; a=np.linalg.norm(V-V.max(0),axis=1); b=np.linalg.norm(V-V.min(0),axis=1); cl=np.divide(b,a+b,out=np.zeros_like(b),where=a+b>0); x=m.greedy(cl); d={'project_details':{'topsis_closeness':cl.tolist()}}
    elif key=='S5':
        need(set(p)=={'weights','provenance'} and p['provenance'].strip(),'Approved AHP weight provenance required');x=m.solve(m.S@weights(p['weights'],m.k),m.el)
    elif key=='S10':
        need(set(p)=={'score_column','provenance'} and p['provenance'].strip(),'Committee score provenance required');s=m.col(p['score_column'],0,10);x=m.solve(s,m.hard&(s>=m.floor))
    elif key in ('H','S8','S9','S6'):
        need({'score_halfwidths','weight_mixes','draws','seed','weight_vectors','max_random_cells'}<=set(p)<={'score_halfwidths','weight_mixes','draws','seed','weight_vectors','max_random_cells','error_distribution','error_sd','error_correlation'}|({'freeze_unanimous'} if key in ('S8','S9') else set()),'Explicit crossed design required'); x,d=crossed(m,p,'S8' if key=='S6' else key)
        if key=='S6':x=m.greedy(np.array(d['first_probability']),secondary=m.s)
    elif key=='S7':
        need(set(p)=={'gamma','deviation_column'},'Explicit robust uncertainty budget and deviations required'); n=m.n; dev=m.col(p['deviation_column'],0); gam=num(p['gamma'],'gamma',0,n); R=hstack([diags(dev),csr_matrix(-np.ones((n,1))),-eye(n)]); z=m.optimize(np.r_[m.s,-gam,-np.ones(n)],aux=n+1,extra=[(R,-np.inf,0)]); x=z[:n].astype(bool)
    elif key=='PB' and 'v13_validation' in p:
        from ita_pb_v13 import run
        x,d=run(m,p,cache=subcache)
    elif key=='PB':
        need(set(p)-{'check_all_optima'}=={'need_column','need_threshold','category_column','scenarios','families','final'},'Explicit policy family required'); C=m.col(p['need_column']); mask=C>=num(p['need_threshold'],'need threshold'); X={}; summary=[]
        for sc in p['scenarios']:
            name=sc['id'];need(name not in X and all(a['id']!=name for a in summary),'Duplicate scenario'); lam=num(sc['lambda'],'lambda',0); obj=m.s*(1+lam*(C-C.mean())/10); policy=sc['kind']; mm=(m.f[p['category_column']].astype(str).to_numpy()==sc['category']) if policy=='catshare' else mask; xx=m.solve(obj,extra=m.policy(policy,mm,sc['q']),allow_infeasible=True); summary.append({'id':name,'feasible':xx is not None,**(m.metrics(xx) if xx is not None else {})});
            if xx is not None:X[name]=xx
        x,d=nested(m,X,p['families'],p['final']);d['scenarios']=summary;d['equity_by_scenario']={k:equity(m,v,C,m.f[p['category_column']].astype(str).to_numpy()) for k,v in X.items()}
        if 'check_all_optima' in p:
            need(p['check_all_optima'] is True,'Request explicit opposite checks')
            stability={}
            for sc in p['scenarios']:
                name=sc['id']
                if name not in X: continue
                obj=m.s*(1+sc['lambda']*(C-C.mean())/10)
                mm=(m.f[p['category_column']].astype(str).to_numpy()==sc['category']) if sc['kind']=='catshare' else mask
                extra=m.policy(sc['kind'],mm,sc['q'])
                ref=X[name]; Z=obj@ref; movable=[]
                for i in range(m.n):
                    alt=m.solve(obj,extra=extra,force={i:int(not ref[i])},allow_infeasible=True)
                    if alt is not None:
                        need(obj@alt<=Z+1e-7,'Better opposite portfolio')
                        if Z-obj@alt<=1e-7:movable.append(m.ids[i])
                stability[name]=movable
            d['switchable_at_1e_7']=stability
        d['policy_map']={k:v.astype(int).tolist() for k,v in X.items()}
        refsc=next(b for b in p['scenarios'] if b['id']==p['final'])
        d['project_details']['min_abs_lambda_change_to_flip']=[min((abs(a['lambda']-refsc['lambda']) for a in p['scenarios'] if a['id'] in X and all(a.get(k)==refsc.get(k) for k in ('kind','q','category')) and X[a['id']][i]!=x[i]),default=None) for i in range(m.n)]
    elif key=='V3':
        need(set(p) in ({'scenarios','families','final'},{'scenarios','families','final','paired_proportional'}),'Explicit call budget scenarios required'); X={};summary=[]
        for sc in p['scenarios']:
            name=sc['id'];need(name not in X,'Duplicate scenario'); B=m.limits(sc['budgets'],m.call,'scenario budgets');xx=m.solve(hi=np.r_[B,m.C]);X[name]=xx;summary.append({'id':name,**m.metrics(xx),'scenario_budget_eur':float(B.sum()*1e6)})
        x,d=nested(m,X,p['families'],p['final']);d['scenarios']=summary
        if 'paired_proportional' in p:
            need(p['paired_proportional'] is True and m.B.sum()>0,'Positive nominal budget required')
            paired=[]
            for sc in p['scenarios']:
                B=m.limits(sc['budgets'],m.call,'scenario budgets')
                prop=m.solve(hi=np.r_[m.B*B.sum()/m.B.sum(),m.C])
                alt=X[sc['id']]
                paired.append(dict(id=sc['id'],switches=int((alt!=prop).sum()),utility_delta=float(m.s@alt-m.s@prop)))
            d['equal_total_comparison']=paired
    elif key=='V2':
        need({'project_ids'}<=set(p)<={'project_ids','local_radii','budget_reduction_grid','round_thresholds'},'Explicit radius targets required'); base=m.solve(); Z=m.s@base; rr=np.full(m.n,np.nan);lr=rr.copy();br=rr.copy();struct=np.zeros(m.n,bool);lookup={v:i for i,v in enumerate(m.ids)};ids=p['project_ids'];need(ids and len(set(ids))==len(ids) and set(ids)<=set(lookup),'Invalid target IDs'); local=p.get('local_radii',False);need(type(local) is bool,'local_radii must be Boolean');grid=p.get('budget_reduction_grid',[]);need(isinstance(grid,list) and len(set(grid))==len(grid),'Explicit distinct reduction factors');grid=sorted(num(v,'cost reduction fraction',0,.999999) for v in grid)
        def radius(i,alt):
            if alt is None:return np.nan
            return max(0,min(Z-m.s@alt,m.s[i]-m.floor)) if base[i] else max(0,Z-m.s@alt,m.floor-m.s[i])
        for j in ids:
            i=lookup[j]; e=m.el.copy(); e[i]=m.hard[i];alt=m.solve(elig=e,force={i:int(not base[i])},allow_infeasible=True);struct[i]=alt is None;rr[i]=radius(i,alt)
            if local:
                force={int(k):int(base[k]) for k in np.flatnonzero(m.cidx!=m.cidx[i])};force[i]=int(not base[i]); a=m.solve(elig=e,force=force,allow_infeasible=True);lr[i]=radius(i,a)
                need(not (np.isfinite(lr[i]) and np.isfinite(rr[i]) and lr[i]+1e-6<rr[i]),'Local radius unexpectedly smaller than global radius')
            if grid and not base[i] and m.el[i]:
                for reduction in grid:
                    costs=m.cost.copy();costs[i]*=1-reduction; A=m.matrix(costs,m.cidx,m.bidx); a=m.solve(A=A,force={i:1},allow_infeasible=True); b=m.solve(A=A,force={i:0});
                    if a is not None and m.s@a>=m.s@b-1e-8:br[i]=reduction;break
        x=base;d={'project_details':{'global_score_radius':rr.tolist(),'structural_no_opposite':struct.tolist(),'local_score_radius':lr.tolist(),'first_grid_cost_reduction_allowing_optimal_inclusion':br.tolist()},'certification':'Global and optional fixed-other-call local single-score thresholds; cost reduction grid identifies possible optimal inclusion, not unique decision; ties unresolved'}
        if 'round_thresholds' in p:
            th=p['round_thresholds'];need(isinstance(th,list) and th and all(num(v,'radius threshold',0)>=0 for v in th) and all(a>=b for a,b in zip(th,th[1:])),'Require descending radius thresholds');d['radius_rounds']=[{'threshold':v,'targeted_stable':int(((rr>v)|struct).sum()),'targeted_unresolved':len(ids)-int(((rr>v)|struct).sum())} for v in th]
    elif key=='V1':
        need(set(p)=={'need_column','need_threshold','risk_column','benefit_floor','equity_grid_eur','risk_grid_eur','augmentation','final_equity_eur','final_risk_eur'},'Explicit MO grids and objective inputs required'); f1=m.s; f2=m.cost*(m.col(p['need_column'])>=p['need_threshold']); f3=m.cost*m.col(p['risk_column'],0,1); Z=m.s@m.solve(); floor=num(p['benefit_floor'],'benefit floor',0,1)*Z; eq=p['equity_grid_eur']; risk=p['risk_grid_eur'];need(eq and risk and len(set(eq))==len(eq) and len(set(risk))==len(risk),'Nonempty unique MO grid'); aug=num(p['augmentation'],'augmentation',0); obj=f1+aug*(f2/max(f2.sum(),1e-12)-f3/max(f3.sum(),1e-12)); summary=[]; X={}
        for a,b in itertools.product(eq,risk):
            a=num(a,'equity floor',0);b=num(b,'risk ceiling',0);xx=m.solve(obj,extra=[(f1[None,:],floor,np.inf),(f2[None,:],a/1e6,np.inf),(f3[None,:],-np.inf,b/1e6)],allow_infeasible=True)
            if xx is not None:X[a,b]=xx;summary.append({'equity_floor_eur':a,'risk_ceiling_eur':b,'utility':float(f1@xx),'need_cost_eur':float(f2@xx*1e6),'expected_risk_cost_eur':float(f3@xx*1e6)})
        final=(p['final_equity_eur'],p['final_risk_eur']);need(final in X,'Final MO grid point infeasible or absent');x=X[final];d={'grid':summary,'certification':'Augmented epsilon-grid component; no exhaustive Pareto claim'}
    elif key=='V4':
        need(set(p)=={'option_column','continuation_probability_column','expected_continuation_value_column','stage_fraction'},'Explicit stage inputs required'); opt=m.col(p['option_column'],0,1);need(np.isin(opt,[0,1]).all(),'Stage candidate flag must be binary');q=m.col(p['continuation_probability_column'],0,1);v=m.col(p['expected_continuation_value_column'],0,10); gamma=num(p['stage_fraction'],'stage fraction',0,1);need(0<gamma<1,'Stage fraction must lie strictly inside (0,1)'); n=m.n;cy=m.cost*(gamma+(1-gamma)*q); A=hstack([m.A,m.matrix(cy,m.cidx,m.bidx)]);link=hstack([eye(n),eye(n)]);z=m.optimize(np.r_[m.s,v],aux=n,aux_upper=(opt*m.el),aux_integer=np.ones(n),A=A,extra=[(link,-np.inf,1)]);x=z[:n].astype(bool);st=z[n:].astype(bool);d={'project_details':{'stage_option':st.tolist(),'state':np.where(x,1,np.where(st,2,0)).tolist()},'expected_cost_eur':float((m.cost@x+cy@st)*1e6),'certification':'Expected cost only; stage options not counted as fully funded; no realised budget guarantee'}
    elif key=='V5':
        need(set(p)=={'quick_columns','panel_columns','full_columns','quick_halfwidth','panel_halfwidth','interview_cost','draws','seed','max_random_cells'},'Explicit independent assessment and cost inputs required');need(m.mode in ('assumption_based','synthetic_fixture'),'Assessment-error scenarios require assumption-based label'); Q=arr(m.f[p['quick_columns']],(m.n,m.k),'quick scores',0,10); P=arr(m.f[p['panel_columns']],(m.n,m.k),'panel scores',0,10); F=arr(m.f[p['full_columns']],(m.n,m.k),'full scores',0,10); T=p['draws'];seed=p['seed'];need(type(T) is int and T>0 and type(seed) is int and 0<=seed<2**32 and 2*T*m.n*m.k<=p['max_random_cells'],'Invalid assessment draw budget');e1=num(p['quick_halfwidth'],'quick halfwidth',0,10);e2=num(p['panel_halfwidth'],'panel halfwidth',0,e1);ic=num(p['interview_cost'],'interview cost',0);rng=np.random.default_rng(seed); sf=F@m.w;oracle=m.solve(sf,m.hard&(sf>=m.floor));sq=Q@m.w;quick=m.solve(sq,m.hard&(sq>=m.floor));sp=P@m.w;panel=m.solve(sp,m.hard&(sp>=m.floor))
        def tri(S,width,force):
            X=[]
            for _ in range(T):
                ss=S.copy();ss[:,1:]=np.clip(ss[:,1:]+width[:,None]*rng.uniform(-1,1,(m.n,m.k-1)),0,10);ss=ss@m.w; X.append(m.solve(ss,m.hard&(ss>=m.floor),force=force))
            return np.mean(X,axis=0)
        pi=tri(Q,np.full(m.n,e1),{});g1=pi==1;r1=pi==0;gray1=~(g1|r1);force={int(i):int(g1[i]) for i in np.flatnonzero(~gray1)};obs=Q.copy();obs[gray1]=P[gray1];pi2=tri(obs,np.where(gray1,e2,e1),force);g2=gray1&(pi2==1);r2=gray1&(pi2==0);gray2=gray1&~(g2|r2);obs[gray2]=F[gray2];force.update({int(i):int(g2[i]) for i in np.flatnonzero(g2|r2)});so=obs@m.w;x=m.solve(so,m.hard&(so>=m.floor),force=force)
        cost=gray1.sum()+ic*gray2.sum();need(float(cost).is_integer() and cost<=m.n,'Equal-cost panel comparator infeasible at approved panel/interview costs; do not cap silently');K=int(cost);pick=rng.choice(m.n,K,replace=False);random=Q.copy();random[pick]=P[pick];sr=random@m.w;xr=m.solve(sr,m.hard&(sr>=m.floor));cut=np.array([sq[quick&(m.cidx==i)].min() if (quick&(m.cidx==i)).any() else m.floor for i in range(m.nc)]);idx=np.argsort(np.abs(sq-cut[m.cidx]),kind='stable')[:K];margin=Q.copy();margin[idx]=P[idx];sm=margin@m.w;xm=m.solve(sm,m.hard&(sm>=m.floor));d={'arms':[{'arm':k,'agreement_with_full':float((v==oracle).mean()),'full_assessment_utility':float(sf@v)} for k,v in [('quick',quick),('panel_all',panel),('random_equal_cost',xr),('margin_equal_cost',xm),('ITA_eval',x)]],'panel_units':float(cost),'false_freeze_green':int(((g1|g2)&~oracle).sum()),'false_freeze_red':int(((r1|r2)&oracle).sum()),'project_details':{'round1_frequency':pi.tolist(),'round2_frequency':pi2.tolist(),'full_assessment_selected':oracle.tolist()},'certification':'Single conditional replicate; no independent-replicate CI or guarantee'}
    elif key=='V6':
        need(set(p)=={'role_column','prediction_column','calibration_truth_column','lower_threshold_column','upper_threshold_column','q','provenance'} and p['provenance'].strip(),'Explicit disjoint calibration/test roles, externally trained predictions and historical thresholds required'); role=m.f[p['role_column']].astype(str).to_numpy();need(set(role)<={'calibration','test','other'} and (role=='calibration').any() and (role=='test').any(),'Require distinct calibration and test projects'); ca=role=='calibration';te=role=='test'; pred=m.col(p['prediction_column'],0,10); lower=m.col(p['lower_threshold_column'],0,10);upper=m.col(p['upper_threshold_column'],0,10);need((lower<=upper).all(),'Competition thresholds inverted'); truth=arr(m.f.loc[ca,p['calibration_truth_column']],(int(ca.sum()),),'calibration labels',0,10);q=num(p['q'],'FDR target',0,1);need(0<q<1,'FDR target inside (0,1)');
        def conf(th,side):
            if side==1:vc=1000*(truth>th[ca])+th[ca]-pred[ca];vt=th[te]-pred[te]
            else:vc=1000*(truth<th[ca])+pred[ca]-th[ca];vt=pred[te]-th[te]
            return (1+np.searchsorted(np.sort(vc),vt,side='right'))/(len(vc)+1)
        def bh(pv):
            order=np.argsort(pv);ok=np.flatnonzero(pv[order]<=q*np.arange(1,len(pv)+1)/len(pv));z=np.zeros(len(pv),bool)
            if len(ok):z[order[:ok[-1]+1]]=1
            return z
        pg=conf(upper,1);pr=conf(lower,-1);G=np.zeros(m.n,bool);R=G.copy();G[te]=bh(pg);R[te]=bh(pr);need(not (G&R).any(),'Conflicting conformal decisions; review before fixing');force={int(i):int(G[i]) for i in np.flatnonzero(G|R)};x=m.solve(force=force);a=np.full(m.n,np.nan);b=a.copy();a[te]=pg;b[te]=pr;d={'project_details':{'p_green':a.tolist(),'p_red':b.tolist(),'green':G.tolist(),'red':R.tolist()},'certification':'Conditional conformal p-values and BH procedure; no FDR guarantee asserted without independent training, exchangeability/dependence proof and external validation'}
    elif key=='V7':
        need(set(p) in ({'groups','group_shares'},{'respondent_weights','bootstrap_draws','seed','provenance'}),'Supply group profiles OR individual respondent vectors for bootstrap'); boot='respondent_weights' in p
        if boot:
            need(p['provenance'].strip(),'Respondent provenance required'); names=list(p['respondent_weights']); Rw=[np.array([weights(w,m.k) for w in p['respondent_weights'][k]]) for k in names];need(len(names)>=2 and all(len(w)>=2 for w in Rw),'At least two respondents per group');W=np.array([w.mean(0) for w in Rw]);share=np.array([len(w) for w in Rw],float);share/=share.sum();B=p['bootstrap_draws'];seed=p['seed'];need(type(B) is int and B>0 and type(seed) is int and 0<=seed<2**32,'Explicit bootstrap draws and seed required');need(B*len(names)+len(names)+2<=m.max_solves-len(m.logs),'Bootstrap exceeds approved solve budget');rng=np.random.default_rng(seed)
        else:
            names=list(p['groups']);need(len(names)>=2,'At least two groups');W=np.array([weights(p['groups'][k],m.k) for k in names]);share=weights(p['group_shares'],len(names))
        SG=m.S@W.T; X=np.array([m.solve(SG[:,i],m.el) for i in range(len(names))]); U=np.array([SG[:,i]@X[i] for i in range(len(names))]);need((U>0).all(),'Zero group optimum; max-min ratios undefined');force={};extra_details={};boot_summary={}
        if boot:
            stable_in=X.all(0);stable_out=(~X).all(0)
            for _ in range(B):
                wb=np.array([w[rng.integers(0,len(w),len(w))].mean(0) for w in Rw]); xb=np.array([m.solve(m.S@w,m.el) for w in wb]);stable_in &= xb.all(0);stable_out &= (~xb).all(0)
            force={int(i):int(stable_in[i]) for i in np.flatnonzero(stable_in|stable_out)};extra_details={'bootstrap_consensus_in':stable_in.tolist(),'bootstrap_consensus_out':stable_out.tolist()};boot_summary={'draws':B,'respondents':int(sum(len(w) for w in Rw)),'stable_in':int(stable_in.sum()),'stable_out':int(stable_out.sum()),'provenance':p['provenance']}
        R=csr_matrix(np.column_stack([(SG/U).T,-np.ones(len(names))]));z=m.optimize(np.r_[np.zeros(m.n),1],aux=1,aux_upper=[1],extra=[(R,0,np.inf)],force=force);x=z[:m.n].astype(bool);xu=m.solve(SG@share);majority=X.sum(0)>len(names)/2;d={'groups':[{'group':k,'ideal':float(U[i]),'maxmin_satisfaction':float(SG[:,i]@x/U[i]),'utilitarian_satisfaction':float(SG[:,i]@xu/U[i])} for i,k in enumerate(names)],'project_details':{'group_approvals':X.sum(0).tolist(),'utilitarian_selected':xu.tolist(),'majority_selected':majority.tolist(),**extra_details},'majority_metrics':m.metrics(majority),'bootstrap':boot_summary,'certification':'Conditional respondent bootstrap, provisional (C); no population guarantee' if boot else 'Supplied profiles; no respondent bootstrap or inferred survey sample'}
    elif key=='V8':
        need(set(p) in ({'scenario_value_columns','rho','beta','provenance'},{'simulation','rho','beta','provenance'}) and p['provenance'].strip(),'Explicit joint scenarios and provenance required')
        V=ext.risk(m,p['simulation']) if 'simulation' in p else np.array([m.col(c,0,10) for c in p['scenario_value_columns']])
        need(len(V)>1,'At least 2 scenarios');rho=num(p['rho'],'rho',0,1); beta=num(p['beta'],'beta',0,.999999);ns=len(V);R=hstack([csr_matrix(V),csr_matrix(-np.ones((ns,1))),eye(ns)]);z=m.optimize(np.r_[(1-rho)*V.mean(0),rho,np.full(ns,-rho/((1-beta)*ns))],aux=1+ns,aux_upper=np.r_[float(V.sum(1).max()),np.full(ns,np.inf)],extra=[(R,0,np.inf)]);x=z[:m.n].astype(bool);vals=V@x;d={'scenarios':[{'scenario':i,'portfolio_value':float(v)} for i,v in enumerate(vals)],'mean':float(vals.mean()),'cvar_lower_tail':float(z[m.n]-z[m.n+1:].mean()/(1-beta)) if rho>0 else None,'certification':'Conditional finite-scenario optimisation, no population risk guarantee'}
    elif key=='V9':
        need(set(p)=={'manipulated_score_columns','audit_target_column','audit_random_column','alternative_weights','penalty'},'Explicit manipulation and equal-size audit inputs required'); S=arr(m.f[p['manipulated_score_columns']],(m.n,m.k),'manipulated scores',0,10); changed=np.any(abs(S-m.S)>1e-9,axis=1); target=m.col(p['audit_target_column'],0,1); random=m.col(p['audit_random_column'],0,1);need(np.isin(target,[0,1]).all() and np.isin(random,[0,1]).all() and target.sum()==random.sum(),'Audit masks binary and equal-sized');need(p['penalty'] in ('exclude','restore'),'Explicit audit penalty required');base=m.solve();X={};sm=S@m.w;X['standard']=m.solve(sm,m.hard&(sm>=m.floor));sw=S@weights(p['alternative_weights'],m.k);X['reweighted']=m.solve(sw,m.hard&(sw>=m.floor))
        for k,mask in [('targeted',target.astype(bool)),('random',random.astype(bool))]:
            ss=S.copy();ss[mask]=m.S[mask];s=ss@m.w;e=m.hard&(s>=m.floor);e=e&~(mask&changed) if p['penalty']=='exclude' else e;X[k]=m.solve(s,e)
        x=X['targeted'];d={'remedies':[{'remedy':k,**m.metrics(v),'new_manipulator_entries':int((v&~base&changed).sum()),'honest_displaced':int((base&~v&~changed).sum())} for k,v in X.items()],'project_details':{k+'_selected':v.tolist() for k,v in X.items()},'certification':'One supplied scenario; no replicated audit-cost or causal claim'}
    elif key=='V10':
        need(set(p)=={'pairs','dependencies','strength','per_project_cap'},'Explicit synergy/dependency list required'); lookup={v:i for i,v in enumerate(m.ids)}; pairs=p['pairs']; n=m.n; k=len(pairs);need(k>0,'At least one evidenced pair required'); I=[];J=[];val=[];seen=set(); strength=num(p['strength'],'strength',0); cap=num(p['per_project_cap'],'synergy cap',0)
        for a in pairs:
            i,j=lookup[a['a']],lookup[a['b']];pair=tuple(sorted((i,j)));need(i!=j and pair not in seen,'Duplicate or self pair');seen.add(pair);I.append(i);J.append(j);val.append(num(a['benefit'],'pair benefit',0)*strength)
        val=np.array(val); E=eye(k); row=np.arange(k);R1=hstack([csr_matrix((np.ones(k),(row,I)),shape=(k,n)),-E]);R2=hstack([csr_matrix((np.ones(k),(row,J)),shape=(k,n)),-E]);R3=hstack([R1.tocsr()[:,:n]+R2.tocsr()[:,:n],-E]); C=csr_matrix((np.r_[val/2,val/2],(np.r_[I,J],np.tile(row,2))),shape=(n,k));extra=[(R1,0,np.inf),(R2,0,np.inf),(hstack([csr_matrix((n,n)),C]),-np.inf,cap*m.s)]
        for dep in p['dependencies']:
            a,b=lookup[dep['requires']],lookup[dep['project']];need(a!=b,'Self dependency');R=csr_matrix(([1.,-1.],([0,0],[a,b])),shape=(1,n+k));extra.append((R,0,np.inf))
        z=m.optimize(np.r_[m.s,val],aux=k,aux_integer=np.ones(k),aux_upper=np.ones(k),extra=extra);x=z[:n].astype(bool);d={'pairs':[{'a':m.ids[i],'b':m.ids[j],'both':bool(x[i] and x[j]),'credited':bool(v),'synergy':float(w*v)} for i,j,v,w in zip(I,J,z[n:],val)],'certification':'Supplied links; optional credited synergy as in reference code, no inferred dependencies'}
    else:raise ValueError('Method unavailable')
    return {'method':key,'status':REGISTRY[key][1],'limitation':REGISTRY[key][2],'selected':x.astype(int).tolist(),'metrics':m.metrics(x),'details':d,'solver_log':m.logs[before:]}


def comparison(m,results):
    summary=[]; selections={};details=[]; logs=[]; portfolio=pd.DataFrame({'project_id':m.ids,'call':m.call[m.cidx],'cost_eur':m.cost*1e6,'nominal_score':m.s});diag={}
    for key,r in results.items():
        summary.append({'method':key,'name':REGISTRY[key][0],'coverage':r['status'],'limitation':r['limitation'],'evidence_mode':m.mode,**r['metrics']}); x=np.array(r['selected'],bool);selections[key]=x;portfolio[key]=x.astype(int); diag[key]={k:v for k,v in r['details'].items() if k!='project_details'}
        for n,v in r['details'].get('project_details',{}).items():portfolio[key+'_'+n]=v
        logs.extend({'method':key,**a} for a in r['solver_log'])
    pairs=[]; switches=[]; percall=[]
    for a,b in itertools.combinations(selections,2):
        x,y=selections[a],selections[b]; u=(x|y).sum(); pairs.append({'method_a':a,'method_b':b,'both':int((x&y).sum()),'only_a':int((x&~y).sum()),'only_b':int((~x&y).sum()),'neither':int((~x&~y).sum()),'jaccard':float((x&y).sum()/u) if u else 1.,'nominal_utility_delta':float(m.s@(x.astype(int)-y.astype(int))),'cost_delta_eur':float(m.cost@(x.astype(int)-y.astype(int))*1e6)})
        for c,i in zip(m.call,range(m.nc)):
            z=m.cidx==i; switches.append({'method_a':a,'method_b':b,'call':c,'both':int((z&x&y).sum()),'only_a':int((z&x&~y).sum()),'only_b':int((z&~x&y).sum()),'neither':int((z&~x&~y).sum())})
    for a,x in selections.items():
        for c,i in zip(m.call,range(m.nc)):
            z=m.cidx==i; percall.append({'method':a,'call':c,'selected':int((z&x).sum()),'cost_eur':float(m.cost@(z&x)*1e6),'nominal_budget_eur':float(m.B[i]*1e6)})
    registry=pd.DataFrame([{'method':k,'name':v[0],'coverage':v[1],'status':'executed_scope' if k in results else 'not_executed','limitation':v[2]} for k,v in REGISTRY.items()]); tables={'ITA coverage register':registry,'ITA portfolio metrics':pd.DataFrame(summary),'ITA project selections and diagnostics':portfolio,'ITA solver register':pd.DataFrame(logs,columns=['method','solve','status','gap','dual_bound','objective','message']),'ITA pairwise comparison':pd.DataFrame(pairs),'ITA switching by call':pd.DataFrame(switches),'ITA call allocations':pd.DataFrame(percall)}
    return tables,diag


def json_safe(v):
    if isinstance(v,dict):return {k:json_safe(a) for k,a in v.items()}
    if isinstance(v,list):return [json_safe(a) for a in v]
    if isinstance(v,(float,np.floating)) and not math.isfinite(v):return None
    if isinstance(v,np.generic):return v.item()
    return v

def execute(f,p,cache=None):
    need(set(p)=={'common','methods','scope','excluded','scope_note'},'ITA parameter keys invalid'); need(p['scope']=='scoped_components','Full 22-method scientific protocol not certified in this build. Use scoped_components with explicit omissions, or stop.'); need(isinstance(p['scope_note'],str) and p['scope_note'].strip(),'Explicit scope note required'); methods=p['methods']; need(isinstance(methods,dict) and methods and set(methods)<=set(REGISTRY),'Specify distinct registered methods'); need(isinstance(p['excluded'],dict) and set(p['excluded'])==set(REGISTRY)-set(methods) and all(isinstance(v,str) and v.strip() for v in p['excluded'].values()),'Every omitted method must be explicitly justified'); need(all(REGISTRY[k][1]!='blocked' for k in methods),'Requested method not implemented; no silent omission')
    m=Model(f,p['common']); results={}
    if p['common']['id']=='Γραμμή αρχείου αιτήσεων':
        need(len(m.ids)==2929 and hashlib.sha256(','.join(m.ids).encode()).hexdigest()=='985e53be3689cd3f69da2e1a90695a13163cc4dc0d3de82cc702075456b974b0','Frozen cohort changed or reordered')
    for k,v in methods.items():
        result=cache(k,None) if cache else None
        if result is None:
            result=json_safe(run_one(m,k,v,subcache=cache))
            if cache:cache(k,result)
        else:
            need(result['method']==k and len(result['selected'])==m.n and np.isin(result['selected'],[0,1]).all(),'Cached method mismatch');m.logs.extend(result['solver_log'])
        results[k]=result
    need(set(results)==set(methods),'Incomplete requested scope'); tables,diag=comparison(m,results); tables['ITA excluded methods']=pd.DataFrame([{'method':k,'reason':v} for k,v in p['excluded'].items()]);
    if 'PB' in results and 'v13' in results['PB']['details']:
        d=results['PB']['details']; v=d['v13']
        tables['ITA-PB canonical scenario outcomes']=pd.DataFrame(d['scenarios'])
        tables['ITA-PB scenario envelope counts']=pd.DataFrame(v['scenario_certificate_summaries'])
        tables['ITA-PB family envelope counts']=pd.DataFrame(v['family_certificates'])
        tables['ITA-PB coverage margin rule']=pd.DataFrame([{**r,'finalist_ids':';'.join(r['finalist_ids'])} for r in v['coverage_margin_sensitivity']])
        tables['ITA-PB Q sensitivity']=pd.DataFrame(v['Q_scenarios'])
        tables['ITA-PB numerical envelope metric bounds']=pd.DataFrame(v['numeric_metric_bounds'])
        tables['ITA-PB direct check summary']=pd.DataFrame(v['direct_check_summary'])
        tables['ITA-PB row permutation checks']=pd.DataFrame(v['row_permutation_checks'])
        if v.get('rpm_global_dominance_challenge') is not None:
            rb=v['rpm_global_dominance_challenge']
            tables['ITA-PB RPM global dominance challenge']=pd.DataFrame(rb['aggregate'])
            tables['ITA-PB RPM challenge summary']=pd.DataFrame(rb['summary'])
            if 'exact_conditional_slice' in rb:
                sl=rb['exact_conditional_slice']
                tables['ITA-PB RPM conditional slice']=pd.DataFrame(sl['aggregate'] or [{'status':sl['status']}])
    baseline={'H':'S8','V5':'S10','V7':'S5',**{k:'S1' for k in ['PB','V1','V2','V3','V4','V6','V8','V9','V10']}}; rows=[]
    for k,b in baseline.items():
        if k not in results or b not in results:continue
        x=np.asarray(results[k]['selected'],bool);y=np.asarray(results[b]['selected'],bool)
        rows.append({'method':k,'matched_baseline':b,'newly_selected':int((x&~y).sum()),'newly_rejected':int((y&~x).sum()),'nominal_utility_delta':float(m.s@(x.astype(int)-y.astype(int))),'nominal_cost_delta_eur':float(m.cost@(x.astype(int)-y.astype(int))*1e6),'interpretation':'Descriptive common metrics; objectives and eligibility may differ'})
    tables['ITA matched baseline comparisons']=pd.DataFrame(rows)
    X=np.array([v['selected'] for v in results.values()],bool);tables['ITA descriptive method consensus']=pd.DataFrame({'project_id':m.ids,'methods_selected':X.sum(0),'methods_compared':len(X),'unanimously_selected':X.all(0),'unanimously_rejected':(~X).all(0)})
    ext.verify(m,results,tables,methods)
    tables['ITA execution receipt']=pd.DataFrame([dict(method=k,rows=m.n,selected=int(sum(r['selected'])),pairs=len(tables['ITA pairwise comparison']),solves=len(r['solver_log']),status='reconciled') for k,r in results.items()])
    return tables,diag
