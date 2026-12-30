"""Brute force all mode and graph paths. No state merging in the enumeration."""
import sys
sys.path[:0]=['/workspace','/tests']
from collections import Counter
from itertools import product
import numpy as np
from reader import materialize
from engine import compute_exact_stream_target, brier_regret, reference_audit
from decoder import advance, unpack
from rewards import audit


def check(seed):
    g=np.random.default_rng(seed)
    def draw(*d): return g.normal(size=d or 3).tolist()
    def norm(x): return np.exp(x)/np.exp(x).sum()
    batches=[]
    for j in range(2):
        sents=[]
        for i in range(2):
            text='mitral gradient and aortic gradient basal'
            sents.append(dict(text=text, reference=text, roots=[[0,1,'MEAS'],[3,4,'MEAS']],
                gold=[[5,5,'ANAT','Located_at',0]], optional=[False],ports=['site'],
                groups=[[[5,5,l,k,d,draw(),draw()] for l,k,d in
                         [('ANAT','Located_at',0),('ANAT','Located_at',1),('OBS-DP','Modify',1)]]]))
        batches.append(dict(sentences=sents,initial=draw(),links=[draw(3,3)],bridge=draw(3,3),
                  recheck=draw(),excess=draw(),penalty=g.uniform(0,3,3).tolist(),quota=1+j,
                  pressure=draw(),escalation=draw(),service=[[0,0],[1,4]][j]))
    target=compute_exact_stream_target(batches)
    states=[(1.,None,0,0,0,0,0,0)]
    previous=None
    errs=[]
    for j,batch in enumerate(batches):
        sites,previous=advance(batch,previous)
        for i,s in enumerate(batch['sentences']):
            ft=target.field_targets[j][i]
            lab=sites[i]
            flow,div=Counter(),Counter()
            modes=np.zeros(3)
            out=[]
            for x,m,c in [(0,20,0),(1,0,1),(2,0,0)]:
                h,r=materialize(s,[x]),materialize(s)
                assert audit(h,r)==reference_audit(h,r)==[m,20,20]
                assert lab.value[lab.rows.index([x])]==2*m+c
            for p,y,q,h,u,w,a,b in states:
                logits=np.array(batch['links'][0][y] if i else batch['initial'])
                if not i and j: logits+=batch['bridge'][y]
                for col,mult in [('pressure',q/5),('escalation',h/3),('excess',int(u>=1+j)),('recheck',a)]:
                    logits+=np.array(batch[col])*mult
                for z,pz in enumerate(norm(logits)):
                    logits_x=[v[5][z]+v[6][z] for v in s['groups'][0]]
                    logits_x[1]-=a*batch['penalty'][z]
                    for x,px in enumerate(norm(logits_x)):
                        m,c=[(20,0),(0,1),(0,0)][x]
                        wt=p*pz*px
                        modes[x]+=wt
                        flow[q,h,m,c]+=wt
                        new=q+a-min(q+a,batch['service'][i])+4*int(x!=0)
                        un,hn=u,max(0,h-1)
                        while new>5:
                            un+=1
                            hn=3
                            new-=1
                        div[new,un,b]+=wt
                        out.append((wt,z,new,hn,un,w+m,b,c))
            states=out
            for k,v in flow.items():
                q,h,m,c=k
                errs.extend([ft.p_flow[k]-v,lab.flow[4*q+h,2*m+c]-v])
            for k,v in div.items():
                q,u,a=k
                errs.extend([ft.p_div[k]-v,lab.div[(101*q+u)*2+a]-v])
            errs.extend(lab.prob-modes)
        bt=target.batch_targets[j]
        br=np.zeros_like(bt.breach)
        ha=np.zeros_like(bt.handoff)
        ref=Counter()
        for p,z,q,h,u,w,a,b in states:
            br[0,w:]+=p
            br[1+int(u>=batch['quota']),w:]+=p
            ha[2*int(h>0)+a,w:]+=p
            ref[q,h,u,a,b,z,w]+=p
        errs.extend((bt.breach-br).ravel())
        errs.extend((bt.handoff-ha).ravel())
        keys,law=previous
        for k,dist in zip(zip(*unpack(keys)),law):
            for (z,w),v in np.ndenumerate(dist):
                errs.append(ref.pop((*k,z,w),0.)-v)
        assert not ref
    assert max(map(abs,errs))<1e-12
    print(seed,len(states),max(map(abs,errs)))


for i in range(6): check(i)
for i in range(20):
    p=np.random.default_rng(i).dirichlet([1,1,1])
    allocations=np.array([(a,b,16-a-b) for a in range(17) for b in range(17-a)])/16
    e=((allocations-p)**2).sum(axis=1)
    assert abs(brier_regret(dict(enumerate(p)),dict(enumerate(allocations[i])))-(e[i]-e.min()))<1e-14
print("Brier floor verified over 153 allocations for each of 20 simplex targets")
