#!/bin/bash
set -eu
cd /workspace
bash /solution/solve.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tests python3 - <<'PY'
import numpy as np
import regimes as g
import ref_model as r
import phantom as p
from ecg_mesh_model import Encoder, register
enc, model = r.RefEncoder(), Encoder()
count = wrong = unlocked = 0
shifts, loads, diffs, lateral = [], [], [], []
for cfg in g.GRADED_REGIMES:
    stream=g.RegimeStream(cfg, enc)
    previous = np.zeros(stream.B)
    prev_c = np.zeros((stream.B, 3))
    for step in range(stream.T):
        trace, cal, s, true = stream.next_tick(step)
        x = true['x']
        # Independently check the sign and frame of both readouts.
        idx = true['index']
        assert np.all((idx==previous) | (s['unlocked']==1))
        angle = np.pi*idx/12
        spin = np.exp(1j*angle)
        delta = spin-np.exp(1j*np.pi*previous/12)
        kick = 1.85*np.column_stack([delta.real,delta.imag,np.zeros(len(angle))])
        a = s['retention'][:,None]
        innovation = true['c'] - a*prev_c - (1-a)*true['u'] - kick
        assert np.max(abs(innovation)) < .25
        previous, prev_c = idx, true['c']
        active = s['unlocked'].astype(bool)
        delta_m = (spin[:, None]-1)*(s['marker'] @ np.array([1,1j]))
        delta_m += (true['u'] @ np.array([1,1j,0]))[:,None]
        lengths = np.real(delta_m*(s['ray'] @ np.array([1,-1j])))
        diff = lengths[active]-s['fringe'][active]
        error = diff-s['pitch']*np.rint(diff/s['pitch'])
        if len(error):
            assert np.median(abs(error))<.12
        loc=register(model,s)
        count += len(x)
        wrong += np.count_nonzero(model.detent!=true['index'])
        unlocked += np.count_nonzero(active)
        lateral.append(loc['lateral'][active]-true['u'][active,:2])
        loads.append(true['c']-true['u'])
        assert np.all(np.abs(s['tags']) <= s['span']) and s['tick']==step
        assert np.all(np.isnan(s['fringe'][~active])) and np.all(np.abs(s['fringe'][active])<=s['pitch']/2)
        if step not in (0,1,2): continue
        clean,lag,phase,xyz=p.render(model,x,s)
        for k,v in zip(('clean','lag','xyz'),(clean,lag,xyz)):
            np.testing.assert_allclose(v,true[k],rtol=1e-12,atol=1e-12)
        C=r.facet_cross(xyz)
        metrics=r.beat_metrics(clean,lag,xyz,C,true['clean'],true['lag'],true['xyz'],true['C'],np.zeros_like(clean))
        assert all(np.max(np.abs(y))==0 for y in metrics.values())
        v, t = np.arange(9600)[None]%192, np.arange(9600)[None]//192
        off=np.zeros_like(phase)
        target=dict(s,vertex=s['vertex']//24*24+(s['vertex']+true['index'][:,None])%24)
        tags=p.tracks(x,phase,target)
        np.testing.assert_allclose(tags,r.tracks(x,phase,target),atol=1e-12)
        dx=xyz-p.positions(x,off,s['radii'],v,t).reshape(xyz.shape)
        diffs.append((dx**2).sum(-1).mean())
        shifts.append(tags-p.tracks(x,phase,s))
        # Known perturbation gives a nonzero analytic work difference.
        moved = xyz.copy()
        moved[:,1,0,1] += .2
        work = r.beat_metrics(clean,lag,moved,r.facet_cross(moved),clean,lag,xyz,C,None)['work_delta']
        def energy(arr):
            return (np.diff(arr,axis=1,append=arr[:,:1])**2).sum((1,3))/.024
        np.testing.assert_allclose(work,energy(moved)-energy(xyz),atol=1e-10)
        # Only the last ring's outer corner of a panel moves. Its upper
        # triangle must reverse while all first triangles remain positive.
        mesh=xyz[:1,:1].repeat(50,axis=1)
        mesh[:, 2, 169] = mesh[:,2,168] + .99*(mesh[:,2,144]-mesh[:,2,145])
        c1=r.facet_cross(mesh)
        assert np.min((c1*c1[:,:1]).sum(-1))>0
        assert not r.check_physical_limits(x[:1],mesh)['orient_ok']
        # Swapping vertices on a face creates an inadmissible panel.
        xyz[:, 2, [1,24]]=xyz[:, 2, [24,1]]
        assert not r.check_physical_limits(x,xyz)['orient_ok']
print('beats',count,'unlocks',unlocked,'index errors incl holds',wrong)
print('phase ablation position RMS mm',np.sqrt(np.mean(diffs)))
for label,x in [('registration effect tags',shifts),('carrier vs fixture',loads),('fringe fit lateral error',lateral)]:
    print(label, 'RMS mm', np.sqrt(np.mean(np.concatenate(x)**2)))
print('reference equivalence, identity score, fold bounds, orientation rejection and clock passed')
PY
