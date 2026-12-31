"""Private sensor invariants, numerical score checks and causal interventions."""
from collections import Counter
import sys
sys.path[:0]=['/tests','/workspace']
import torch
import numpy as np
import hidden_phantom as hp
import grader
from frozen_ref import GaussianBranchDisentangler as Branch
from model import GaussianBranchDisentangler as Adapter
rng=np.random.default_rng(581913)
assert np.allclose(np.mean(hp.PILOT_P**2,axis=1),2.25**2)
assert np.allclose(hp.PILOT_P@hp.BASIS_LO.T,0)
assert np.allclose(hp.PILOT_P@hp.BASIS_HI.T,0)
for i,j in hp.GRID_EDGES:
    assert abs(hp.PILOT_P[i]@hp.PILOT_P[j])<1e-10
for regime in hp.REGIMES:
    c,s=hp._sample_latents(rng,256,regime)
    assert np.max(abs(c[:,[0,1,2,14,15]]))==0
    assert c.min()>=-1.4 and c.max()<=.9
    z=s[:,None]+np.exp(.5*s[:,None])*c
    for b,basis in enumerate([hp.BASIS_LO,hp.BASIS_HI]):
        amp=(hp.REF_RMS*np.exp(z))[:,:,3*b:3*b+3]
        wave=hp._synthesize_band_waveforms(rng,basis,amp)
        assert np.allclose(np.mean(wave**2,axis=-1),amp**2)
    n=0
    for event in c:
        h,t=hp._session_artifacts(rng,regime,event)
        assert abs(h).max()<=.52 and np.allclose(np.exp(t)*np.exp(-t),1)
        ix=np.flatnonzero(t)
        if ix.size:
            n+=1
            assert 2<=len(ix)<=6 and ix[0]>=3 and ix[0]<=11 and ix[-1]<=13
            assert (np.diff(ix)==1).all() and np.ptp(t[ix])<=.03600001
            assert np.max(abs(t))<=.273 and np.min(abs(t[ix]))>=.097-1e-8
        pairs=hp._sample_matching(rng,6)
        mix=hp._pairs_to_L(pairs,rng.uniform(.13,.36,len(pairs)))
        assert np.allclose(mix,mix.T) and np.allclose(mix.sum(1),1.)
        assert np.linalg.eigvalsh(mix).min()>=.28-1e-9
    print(regime,n,'of 256 trials with private tilt')
    assert 0<n<256
print('Pilot, mixing, private tilt, field bounds and RMS invariants passed')
for i in (0,9):
    sample=hp.generate_cohort(i)
    C,S=sample['q_C'],sample['q_S']
    args=Adapter.prepare(sample['q_eeg'],sample['q_maps'],tuple(sample['cal_'+k] for k in ['eeg','maps','C','S']))
    x,s,p=[np.asarray(v,dtype=np.float32) for v in args]
    trace=Counter()
    def evaluate(desc,grid,gate=6):
        model=Branch(6,num_transition_components=2,remove_gate_init=gate).eval()
        if desc=='original':
            for name,layer in model.named_children():
                if name.startswith('layer'):
                    layer.register_forward_hook(lambda m,t,o,k=name:trace.update([k]))
                    if layer.filter_generator is not None:
                        layer.filter_generator.register_forward_hook(lambda m,t,o,k=name:trace.update([k+'_predict']))
        ch,sh=[t.numpy().astype(float) for t in model.decode(*map(torch.as_tensor,[grid,s,p]))]
        ok,msg,stats,metric=grader._cohort_error_stats(ch,sh,C,S)
        assert ok,msg
        d=ch-C
        dz=(sh-S)[:,None]+np.exp(.5*sh[:,None])*ch-np.exp(.5*S.astype(float)[:,None])*C
        active=d[:,3:-2]
        rows=active.reshape(len(C),11,2,3)
        expected=[d[C<-.35],sh-S,np.diff(d,axis=1),rows[...,0]-rows[...,2],dz,active[abs(C[:,3:-2].astype(float))<.05]]
        for key,e in zip(grader.METRIC_NAMES,expected):
            assert abs(np.linalg.norm(e.ravel())/np.sqrt(e.size)-metric[key])<1.e-12
        print(i,desc,*(round(v,6) for v in metric.values()))
    evaluate('original',x)
    print(trace)
    assert [trace[f'layer{i}_{branch}'] for i,branch in enumerate(['static','dynamic']*2,1)]==[1]*4
    assert trace['layer2_dynamic_predict']==trace['layer4_dynamic_predict']==16
    evaluate('disable_removal',x,-20)
    evaluate('shrink',.80*x+.20*s[:,None,None])
    evaluate('smooth',.60*x+.20*(np.roll(x,-1,2)+np.roll(x,1,2)))
    evaluate('spatial_pool',.8*x+.2*x[:,:,:,[2,1,0,5,4,3]])
    del sample
