"""Independent row-camera and metric checks on the frozen forward model."""
import numpy as np
import synth_endoscope as s
from run_grader import score_burst,check_physical_invariants
from renderer import lift

original=s._intersect_rays
errors=[]
def verify_intersection(surface,R,t,K,scan):
    z,p,n,c=original(surface,R,t,K,scan)
    h,w=z.shape
    ys,xs=np.indices((h,w))
    phase=(ys-(h-1)*.5)/(.5*(h-1))
    cam=p@R.T+t+phase[...,None]*(scan[0]+phase[...,None]*scan[1])
    proj=cam@K.T
    errors.append([np.max(abs(proj[...,:2]/proj[...,2:]-np.dstack([xs,ys]))),
                   np.max(abs(cam[...,2]-z)), np.max(abs(np.linalg.norm(n,axis=2)-1))])
    return z,p,n,c
s._intersect_rays=verify_intersection
for i,r in enumerate(s.REGIMES):
    b=s.generate_burst(r,974347+i)
    P,D,C,Q=(b[k] for k in ('poses_gt','depth_gt','rgb_gt','scan_gt'))
    assert not check_physical_invariants(P,D,C,Q)
    sc,err=score_burst(P,D,C,b,Q)
    assert not err and sc['scan_mm']==0 and sc['depth_mm']==0 and sc['color']==0
    assert sc['rotation_deg'] < 1.e-5 and sc['normal_deg'] < 1.e-5
    q=Q.copy()
    q[1:]=0
    sc,err=score_burst(P,D,C,b,q)
    e=np.mean([np.linalg.norm((j/23.5-1)*a+(j/23.5-1)**2*d) for a,d in Q[1:] for j in range(48)])
    assert abs(sc['scan_mm']-e)<1.e-12
    for j,block in [(0,[[0,.1,0],[0,0,0]]),(1,[[0,0,0],[0,np.nan,0]]),
                    (1,[[0,2.1,0],[0,0,0]]),(1,[[0,0,0],[1.6,1.6,0]])]:
        q=Q.copy()
        q[j]=block
        assert check_physical_invariants(P,D,C,q)
maxerr=np.max(errors,axis=0)
print(len(errors),'ray grids. Max reprojection (px), Z (mm), normal length errors',maxerr)
assert np.max(maxerr)<1.e-10
print('12 self-render tests, zero-motion scoring checks and 48 invalid scan checks passed.')
