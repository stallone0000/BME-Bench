"""Cross-check vectorized scoring against literal per-source definitions."""
from pathlib import Path
import numpy as np, torch
import run_eval as ev
import panel
torch.set_num_threads(2)
net=panel.frozen()
with np.load(panel.ROOT/'panel.npz') as f:
    ref,program=f['reference'],f['programs']
def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
anchors=normalize(panel.readout(net,panel.encode_panel(net,ref))[0].numpy().astype(float))
def rms(x):
    return np.mean(np.square(x))**.5
def L(x,y):
    return np.sum((np.sqrt(x)-np.sqrt(y))**2)
for k,regime in enumerate(ev.REGIMES):
    rng=np.random.default_rng(43+k)
    data=ev.generate_scored_cohort(rng,regime,k,ref,program)
    ins=data['inputs']
    truth=data['truth']
    y=truth['Y']
    n=len(y)
    block=ins['block']
    lin=truth['lineage']
    assert np.all(block.reshape(-1,3)==block[::3,None]) and np.all(np.bincount(block)==24)
    assert np.allclose(y.sum(1),1) and np.all(ins['counts'].sum(1)>0)
    h=rng.normal(0,.06,(n,4,24)).astype('f')
    h-=h.mean(1,keepdims=True)
    p=(y+y[::-1]*.35)/1.35
    assert ev.validate_output((p,h),n)[0]
    for bad in [(p*.99,h),(p,h+.01),(p,10*h),(p,h.astype(np.float16))]:
        assert not ev.validate_output(bad,n)[0]
    truth['share'][0]=.5
    ok,_,measured=ev.score_prediction(net,panel.encode_panel,panel.readout,anchors,p,h,truth,block)
    assert ok
    z=panel.encode_panel(net,np.vstack((p,y)))
    q0=panel.readout(net,z[:n])[1].numpy().astype(float)
    z[:n]+=torch.from_numpy(h)
    pooled,decoded=panel.readout(net,z)
    q=decoded.numpy()[:n].astype(float)
    vec=normalize(pooled.numpy().astype(float))
    e=vec[:n]-vec[n:]
    u=[];v=[];groups={}
    for i in range(n):
        t=3*(i//3)
        u.append(e[i]-e[lin==lin[i]].mean(0))
        v.append(e[i]-e[t:t+3].mean(0))
        weak=i if truth['share'][i]<.5 else t+(i+1)%3
        label=(block[i],truth['z1'][i],truth['z2'][i])
        groups.setdefault(label,[]).append((i,weak))
    context=sum(len(pairs)*(rms(e[list(first)].mean(0))+rms(e[list(second)].mean(0))) for pairs in groups.values() for first,second in [zip(*pairs)])/(2*n)
    diff=np.log1p(1e4*q)-np.log1p(1e4*y)
    changes=[]
    for d in range(6):
        for l in range(6):
            base,challenge=[diff[(lin==l)&(block//2==2*d+j)] for j in [0,1]]
            if min(len(base),len(challenge))>=4:
                changes.append(challenge.mean(0)-base.mean(0))
    assert len(changes)>=8
    scores=[rms(e@anchors.T),np.hypot(rms(u),rms(v))/np.sqrt(2),context,
            np.sqrt(L(q,y)/(2*n))+.25*L(q,p)/max(1e-12,L(q0,p)),rms(changes)]
    delta=max(abs(measured[m]-x) for m,x in zip(ev.METRICS,scores))
    print(regime, 'eligible',len(changes),'max error',delta)
    assert delta<1e-10
print('All metric checks passed')
