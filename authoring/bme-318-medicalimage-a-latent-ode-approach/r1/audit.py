import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import modules as m, measures
import verify_submission as v
faces = m.topology()
edges = np.concatenate([faces[:,[k,(k+1)%3]] for k in range(3)])
assert len(np.unique(edges,axis=0)) == len(edges)
assert set(map(tuple,edges)) == set(map(tuple,edges[:,::-1]))
assert 74-len(edges)//2+len(faces)==2
print('closed directed mesh Euler characteristic 2',faces.shape)
rng=np.random.default_rng(88702)
banks=m.dynamics([70.]*12)
for i,spec in enumerate(v.REGIME_SPECS):
    c,tr=v.generate_regime_case(m,faces,spec,i,70.,banks[i],rng)
    assert c['phase'].shape==c['xyz'].shape
    assert np.nanmax(abs(c['phase']))<=np.pi
    assert np.allclose(c['axes']@c['axes'].transpose(0,2,1),np.eye(3))
    assert np.isfinite(c['phase']).any() and np.isnan(c['phase']).any()
    metrics,issues=v.score_subject(m,measures,faces,c,tr,tr['Z'],tr['clocks'])
    assert not issues and max(metrics.values()) < 1e-5
    p=tr['clocks'].copy()
    p[:,0]+=.002
    metrics,issues=v.score_subject(m,measures,faces,c,tr,tr['Z'],p)
    assert issues and abs(metrics['timing']-2.)<1e-9
    p[3:,0]-=.004
    metrics,issues=v.score_subject(m,measures,faces,c,tr,tr['Z'],p)
    assert not issues and abs(metrics['timing']-2.)<1e-9
    dense=m.decode(c['ed'],c['fields'],c['bank'],tr['Z'],np.arange(1024)/1024.)
    gap=v.min_face_dot_ratio(dense,faces)-v.continuous_orientation(m,c,tr['Z'],faces)
    assert -1e-12 <= gap < .0002
print('all families: phase bounds, orthonormal axes, missingness, self error, timing offset, dense orientation check passed')
class Toy:
    @staticmethod
    def decode(*args):
        # Both endpoints are orientation preserving, but collapse halfway.
        u=np.tile(np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]),(128,1,1,1))
        u[1]*=-1
        return u
assert v.continuous_orientation(Toy,c,None,np.array([[0,1,2]]))==0
print('between-knot face collapse detected')
