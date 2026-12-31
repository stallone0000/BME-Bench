"""Private independent checks on physical routing, tag semantics, scoring and posterior sums."""
import sys
import numpy as np
import torch
sys.path[:0] = ['/workspace','/tests']
import panel
import verify as v
from inverse import Registration

torch.set_grad_enabled(False)
torch.set_num_threads(2)

def generate(regime):
    # Inspect generator locals only in this offline authoring audit.
    def record(frame,event,arg):
        if frame.f_code == v.make_synthetic_field.__code__ and event == 'return':
            info.update(frame.f_locals)
    info={}
    sys.setprofile(record)
    try:
        result = v.generate_regime_field(panel,regime,23)
    finally:
        sys.setprofile(None)
    return result,info

for regime in v.REGIMES:
    (ps,genes,a,truth),sim = generate(regime)
    cells = a['pairs'].numpy().reshape(len(a['pairs']), -1, 4)
    assert np.all(np.ptp(a['depth'].numpy()[cells],axis=-1)==0)
    assert abs(sim['signature'].sum()) < 1e-10
    assert np.allclose(sim['log_m'].sum(0),0) and np.allclose(sim['log_m'].sum(1),0)
    assert (sim['bath'][:,1:] != sim['bath'][:,:-1]).any()
    for b in (0,1):
        cols = np.flatnonzero((a['band'].numpy() == b) & (a['counts'][0].numpy() >= 0))
        before = sim['X'][cells][...,cols]
        after = a['counts'].numpy()[cells][...,cols]
        assert (before.sum(2) == after.sum(2)).all()
        for c,h in np.ndindex(cells.shape[:2]):
            shift = truth['s'][c,h,b]
            for slot in range(4):
                assert np.array_equal(after[c,h,slot],before[c,h,slot ^ shift])
            for bit in (0,1):
                target = ((shift >> bit)&1) ^ sim['bath'][c,h] ^ sim['polarity'][c,0]
                assert target == sim['indicated'][c,2*h+bit,b]
    k = 3*truth['l'] + truth['r']
    perfect = torch.eye(15,dtype=torch.double)[k]
    assert not v.score_field(perfect,torch.from_numpy(truth['f']),truth).any()
    w,f = panel.run(ps,genes,a)
    losses = v.score_field(w,f,truth)
    wp = w.numpy()
    diffs = wp.reshape(-1,5,3)-perfect.numpy().reshape(-1,5,3)
    A = (diffs.sum(2)**2).sum(1)/2
    R = (diffs.sum(1)**2).sum(1)/2
    U = a['counts'][0].numpy()<0
    Y = truth['P'][:,U]
    J = ((np.sqrt(wp @ Y) - np.sqrt(Y[k]))**2).mean(1)*500000
    boundary=set()
    for rows,labels in zip(a['paths'].numpy(),[truth['l'],truth['r']]):
        for row in rows:
            for i,j in zip(row,row[1:]):
                if labels[i] != labels[j]:
                    boundary.update([i,j])
    discord=[]
    for c,h in np.ndindex(cells.shape[:2]):
        if sim['bath'][c,h] != sim['polarity'][c,0] and len(set(truth['s'][c,h])) == 2:
            discord.extend(cells[c,h])
    active = (k%3 != 0)
    direct = [A.mean(),R[active].mean(),R[~active].mean(),
              np.linalg.norm(f.numpy()-truth['f'])/np.sqrt(len(k)),
              J[discord].mean(),J[list(boundary)].mean()]
    np.testing.assert_allclose(direct,losses,rtol=1e-11)
    flipped = dict(a,tags=a['tags'].clone())
    flipped['tags'][::2] = a['tags'][::2].flip(-1)
    w2,f2=panel.run(ps,genes,flipped)
    delta=max((w-w2).abs().max().item(),(f-f2).abs().max().item())
    print(regime,'routing, tags, six losses, perfect truth OK, wiring relabel delta',delta)
    assert delta<1e-6

# Exact enumeration on a single two-packet cartridge with three local hypotheses.
rng=np.random.default_rng(112)
tags=rng.poisson(.8,size=(1,4,2,2))
reg=Registration(tags,np.array([1,0]))
reg.table=rng.random((2,16,3))
reg.offset=rng.normal(size=(2,16))
prior=rng.dirichlet(np.ones(3),size=8)
est=reg.observe(prior)*prior
est/=est.sum(1,keepdims=True)
exact=np.zeros_like(est)
for wire in range(2):
    for left,right in np.ndindex(16,16):
        mass=1.
        states=[]
        for h,phase in enumerate((left,right)):
            a,b=divmod(phase,4)
            for channel,shift in enumerate((a,b)):
                for k in (0,1):
                    target=((shift>>k)&1)^wire^(1-h)
                    mass*=(.84/.16)**tags[0,2*h+k,channel,target]
            for slot in range(4):
                pos=4*(slot^a)+(slot^b)
                prob=prior[4*h+slot]*reg.table[h,pos]*np.exp(reg.offset[h,pos])
                mass*=prob.sum()
                states.append(prob/prob.sum())
        flips=(left^right).bit_count()
        exact+=mass*.17**flips*.83**(4-flips)*np.array(states)
exact/=exact.sum(1,keepdims=True)
np.testing.assert_allclose(exact,est,rtol=1e-12)
print('All 512 wiring and registration histories agree with factorized posterior.')
