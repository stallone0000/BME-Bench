"""Independent metric calculation and instrumentation on the actual scanner."""
import numpy as np
import agent,buffer,entropy,evaluate
from phantoms import cine
from threadpoolctl import threadpool_limits

counts={}
def watch(mod,name):
    fn=getattr(mod,name)
    counts[name]=0
    def wrapper(*args,**kwargs):
        counts[name]+=1
        return fn(*args,**kwargs)
    setattr(mod,name,wrapper)

# Alternate optimum calculation permits overlaps and truncated edge windows.
def optimum(w):
    prefix=np.r_[0.,w.cumsum()]
    pos=np.arange(96)
    hi=np.minimum(96,pos+4)
    lo=np.maximum(0,pos-3)
    score=prefix[hi]-prefix[lo]
    inc=prefix[hi]-prefix[np.maximum(hi[:,None],lo)]
    inc[pos[:,None]>=pos]=-np.inf
    for i in range(3):
        score=(score[:,None]+inc).max(0)
    return score.max()

def independent(r):
    stream=cine(r,[312001,r,3])
    last=next(stream)[0]
    scan=agent.Scanner(last.copy(),12)
    err=[np.zeros_like(last)]
    raw=[]
    reference=[]
    refresh=[]
    history=[]
    intervals=[]
    for t,(x,y) in enumerate(stream,1):
        batch=scan.state.selected_lines.copy()
        ref=batch[:4]
        fast=batch[4:]
        m=np.where(scan.state.mask[...,2],y,0)
        m[:,ref]=x[:,ref]
        out=scan.step(m)
        err.append(out-x)
        raw.append(err[-1][:,fast])
        p=scan.state.posterior_samples[...,2]
        lower,upper=p.min(0),p.max(0)
        score=upper-lower+10*((lower-x).clip(0)+(x-upper).clip(0))
        intervals.append(np.delete(score,ref,axis=1))
        history.append(batch)
        if t>=3:
            chosen=np.concatenate(history[-3:])
            refresh.extend(min(abs(int(k)-j) for k in chosen)**2 for j in range(96))
        if t>=2:
            grad=np.diff(x,axis=1)
            d=np.column_stack([grad[:,0],(grad[:,1:]+grad[:,:-1])*.5,grad[:,-1]])
            w=np.linalg.norm(d,axis=0)**2+.35*np.linalg.norm(x-last,axis=0)**2
            ids={j for k in ref for j in range(max(0,k-3),min(96,k+4))}
            target=optimum(w)
            np.testing.assert_allclose(target,evaluate.best(w),atol=1e-13,rtol=1e-13)
            reference.append(1-sum(w[list(ids)])/target)
        last=x
    rms=lambda x: np.linalg.norm(x)/np.sqrt(np.size(x))
    return np.array([rms(err[1:]),rms(raw),rms(np.diff(err,axis=0)),
                     np.sqrt(np.mean(reference)),np.mean(refresh),np.mean(intervals)])

with threadpool_limits(1):
    expected=np.array([evaluate.root(evaluate.case(r,[312001,r,3])) for r in range(8)])
    for key in ['recover','beliefs_to_recovered_frame','hard_projection','pixelwise_entropy']:
        watch(agent,key)
    watch(buffer.FrameBuffer,'shift')
    watch(entropy,'pairwise_pixel_gaussian_error')
    watch(agent.Perception,'posterior_sample')
    watch(agent.Selector,'sample')
    got=np.array([independent(r) for r in range(8)])
    print(counts)
    assert all(n==8*(18+int(name=='shift')) for name,n in counts.items())
    print('max absolute error',abs(expected-got).max(axis=0))
    np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0)
    for w in [np.zeros(96),np.ones(96),np.arange(96)**2,np.eye(96)[0]+np.eye(96)[-1]]:
        assert optimum(w)==evaluate.best(w)
