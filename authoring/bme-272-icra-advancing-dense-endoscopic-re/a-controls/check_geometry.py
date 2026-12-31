"""Check the lifted point field independently of both registration methods."""
import numpy as np
from renderer import lift, render
from synth_endoscope import generate_suite
from run_grader import score_burst
from scipy.spatial.transform import Rotation
import sys

suite, boundaries = generate_suite(master_seed=int(sys.argv[1]))
lo, hi, mass_min = np.inf, 0., 1.
bursts = [b for _,group in suite for b in group] + [b for _,b in boundaries]
assert len(bursts)==87
for burst in bursts:
    K,z,rgb,q = (burst[k] for k in ('K','depth_gt','rgb_gt','query'))
    h,w = z.shape
    assert np.isfinite(z).all() and np.isfinite(rgb).all()
    assert np.array_equal(burst['prior'][0], np.eye(4))
    lo, hi = min(lo,z.min()), max(hi,z.max())
    assert lo>18 and hi<65 and rgb.min()>=0 and rgb.max()<=1
    cloud,n,s2 = lift(z,rgb,K)
    y,x = np.indices(z.shape)
    a = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T*z[...,None]
    assert np.abs(a-cloud[...,:3]).max()<1e-5
    b = np.cross(a[2:,1:-1]-a[:-2,1:-1],a[1:-1,2:]-a[1:-1,:-2])
    assert np.abs(b/np.linalg.norm(b,axis=-1,keepdims=True)-n[1:-1,1:-1]).max()<2e-5
    assert np.allclose(s2,(z/K.diagonal()[:2].mean())**2,rtol=2e-6)
    assert np.rad2deg(Rotation.from_quat(np.roll(q[:4], -1)).magnitude())<3
    assert np.max(np.abs(q[4:]))<=1
    out,mass=render(z,rgb,K,q)
    mass_min=min(mass_min,mass[6:-6,6:-6].min())
    if burst is bursts[0]:
        sc,err=score_burst(burst['poses_gt'],z,rgb,burst)
        assert not err and max(v for k,v in sc.items() if k!='min_mass') < 1.e-5
        print('Self comparison',sc)
assert mass_min>=.1
print('Checked',len(bursts),'range',lo,hi,'minimum clean mass',mass_min)
