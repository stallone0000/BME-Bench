"""Independent scalar reductions on one causal trace with function counting."""
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.signal import convolve2d
import agent, buffer, entropy
import evaluate
from phantoms import cine

seed=[25031,3,1]
calls={}
def count(mod,key):
    fn=getattr(mod,key)
    calls[key]=0
    def instrument(*args,**kwargs):
        calls[key]+=1
        return fn(*args,**kwargs)
    setattr(mod,key,instrument)
for key in ['recover','hard_projection','beliefs_to_recovered_frame','pixelwise_entropy']:
    count(agent,key)
count(entropy,'pairwise_pixel_gaussian_error')
count(buffer.FrameBuffer,'shift')
count(agent.Selector,'line_variance')
count(agent.Perception,'posterior_sample')
count(agent.Selector,'sample')
with threadpool_limits(1):
    target=np.stack(list(cine(3,seed)))
    scan=agent.Scanner(target[0].copy(),12)
    frames=[target[0]]
    miss=[]
    score=[]
    for t,truth in enumerate(target[1:],1):
        acquired=scan.state.selected_lines
        y=np.zeros_like(truth)
        y[:,acquired]=truth[:,acquired]
        frames.append(scan.step(y))
        vals=scan.state.belief_distribution[...,0]
        l,u=vals.min(0),vals.max(0)
        score.append(np.delete(u-l+10*((l-truth).clip(0)+(truth-u).clip(0)),acquired,axis=1))
        if t>1:
            d=np.empty_like(truth)
            d[:,1:-1]=(truth[:,2:]-truth[:,:-2])/2
            d[:,0]=truth[:,1]-truth[:,0]
            d[:,-1]=truth[:,-1]-truth[:,-2]
            rest=[j for j in range(96) if all(abs(j-int(k))>2 for k in acquired)]
            miss.append(np.linalg.norm(d[:,rest])/np.linalg.norm(d))
    print(calls)
    assert all(v==18+(k=='shift') for k,v in calls.items())
    err=np.stack(frames)-target
    rms=lambda x: np.linalg.norm(x)/np.sqrt(x.size)
    bias=np.stack([convolve2d(np.pad(f,2,mode='edge'),np.full((5,5),.04),mode='valid') for f in err[1:]])
    reference=np.array([rms(err[1:]),rms(err[1:,:,1:]-err[1:,:,:-1]),rms(err[1:]-err[:-1]),rms(bias),np.mean(miss),np.mean(score)])
    got=evaluate.root(evaluate.case(3,seed)[0])
    print('absolute differences',abs(reference-got))
    np.testing.assert_allclose(got,reference,atol=1e-12,rtol=0)
