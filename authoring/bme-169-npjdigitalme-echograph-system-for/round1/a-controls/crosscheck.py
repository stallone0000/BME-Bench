"""Independent short-path enumeration including a bridge, diversion and recovery."""
import sys
sys.path[:0]=['/workspace','/tests']
from itertools import product
from copy import deepcopy
import numpy as np
from reader import materialize
from relation import RelationExtractor
from utils import tokenize
from workloads import generate_boundary_decode_cases
from measure import Law, tables, reference_audit_counts
from decoder import advance
from rewards import audit


def normalize(x):
    return np.exp(x)/np.exp(x).sum()


def check(seed):
    gen=np.random.default_rng(seed)
    batches=[]
    fixture=generate_boundary_decode_cases(None,None,tokenize)[1][1]
    for step in range(2):
        batch=deepcopy(fixture)
        batch['sentences']=batch['sentences'][:2]
        batch.update(initial=gen.normal(size=3).tolist(),bridge=gen.normal(size=(3,3)).tolist(),
                     links=gen.normal(size=(1,3,3)).tolist(),service=([0,0] if not step else [1,4]),
                     pressure=[2.,1.,-2.],escalation=[-2.,3.,.5])
        batches.append(batch)
    paths=[(1.,None,0,0,0,0)]
    law=Law()
    state=None
    maxerr=0
    for batch in batches:
        labs,state=advance(batch,state)
        for i,(s,sd,lab) in enumerate(zip(batch['sentences'],tables(batch),labs)):
            gp,flow,div,pmf=law.advance(batch,i,sd)
            obs=[np.zeros_like(x) for x in (gp,flow,div,pmf)]
            extended=[]
            choices=[(0,1),(1,0)]
            A=np.array([sum((np.add(g[j][5],g[j][6]) for j,g in zip(c,s['groups']))) for c in choices])
            for wt,prev,q,h,u,total in paths:
                b=np.array(batch['initial']) if i==0 else np.array(batch['links'][0][prev])
                if i==0 and prev is not None: b+=batch['bridge'][prev]
                Z=normalize(b+q*np.array(batch['pressure'])/5+h*np.array(batch['escalation'])/3)
                for z in range(3):
                    for j,p in enumerate(normalize(A[:,z])):
                        x=choices[j]
                        hyp,ref=materialize(s,x),materialize(s)
                        assert audit(hyp,ref)==reference_audit_counts(hyp,ref)
                        m=20 if j==0 else 0
                        assert audit(hyp,ref)==[m,20,20]
                        v=wt*Z[z]*p
                        nq=max(q-batch['service'][i],0)+4*j
                        nu=u
                        nh=max(0,h-1)
                        while nq>5: nq-=1; nu+=1; nh=3
                        extended.append((v,z,nq,nh,nu,total+m))
                        obs[0][sd['legal_to_idx'][x]]+=v
                        obs[1][q,h,m]+=v
                        obs[2][nq,nu]+=v
                        obs[3][total+m]+=v
            paths=extended
            idx=[lab.rows.index(list(x)) for x in sd['legal']]
            for got,expected,oracle in zip((gp,flow,div,pmf),obs,(lab.prob[idx],lab.flow.reshape(flow.shape),lab.div[:,:div.shape[1]],pmf)):
                maxerr=max(maxerr,np.max(abs(got-expected)),np.max(abs(oracle-expected)))
        strat=np.zeros((2,len(pmf)))
        for p,z,q,h,u,t in paths: strat[int(h>0),t]+=p
        actual=state[:,:,0].sum(1).reshape(6,4,-1).sum(0)
        full=np.stack([actual[0],actual[1:].sum(0)])
        other=np.zeros_like(full)
        for (_,h),v in law.alpha.items(): other[int(h>0)]+=v[0].sum(1)
        maxerr=max(maxerr,np.max(abs(full-strat)),np.max(abs(other-strat)))
    assert maxerr<1e-12
    print(seed,len(paths),maxerr)


for seed in range(6): check(seed)
