"""Recheck the physically paired assay and scoring independently of inference."""
from pathlib import Path
import sys
sys.path[:0] = ['/workspace','/tests']
import torch
from panel import run, checkpoint, profiles
import verifier_workloads as vw

torch.set_grad_enabled(False)
torch.set_num_threads(2)
# Capture the simulated source counts and verify the orientation operation.
nb,readout=vw._sample_nb,vw.readout
def record_counts(*args):
    global source
    x=nb(*args)
    source=x.clone()
    return x
def record_pairs(*args):
    global switches
    result=readout(*args)
    switches=result[3]
    return result
vw._sample_nb=record_counts
vw.readout=record_pairs
for n, (name,_,cfg) in enumerate(vw.regimes()):
    seed=831118+n
    g,a,t=vw.generate_field(cfg,seed,471162+n)
    ids=a['pairs']
    assert torch.equal(a['depth'][ids[...,0]],a['depth'][ids[...,1]])
    seen=a['counts'][0]>=0
    for b in (0,1):
        cols=seen & (a['band']==b)
        expected=source[ids][...,cols]
        observed=a['counts'][ids][...,cols]
        swapped=switches[...,b].bool()
        assert torch.equal(observed[~swapped],expected[~swapped])
        assert torch.equal(observed[swapped],expected[swapped].flip(1))
        assert torch.equal(expected.sum(2),observed.sum(2))
    assert (t['split'][ids]==(switches[...,0]!=switches[...,1])[...,None]).all()
    truth=torch.nn.functional.one_hot(t['l']*3+t['r'],15).double()
    assert all(x==0 for x in vw.score_field(truth,t['f'],a,t).values())
    w,f=run(seed,g,a)
    baseline=vw.score_field(w,f,a,t)
    # Re-label the recording slots of a whole band on alternate cartridges
    # and invert its index labels. Physical cells and predictions stay put.
    clone={k:v.clone() if torch.is_tensor(v) else v for k,v in a.items()}
    rows=ids[::2].reshape(-1,2)
    cols=torch.where(a["band"]==0)[0]
    clone["counts"][rows[...,None],cols]=a["counts"][rows.flip(1)[...,None],cols]
    clone["tags"][::2,:,0]=a["tags"][::2,:,0].flip(-1)
    wt,ft=run(seed,g,clone)
    diff=max(float((wt-w).abs().max()),float((ft-f).abs().max()))
    print(name, 'mass, routing, perfect score OK. Relabel max delta', diff)
    assert diff<1e-6
