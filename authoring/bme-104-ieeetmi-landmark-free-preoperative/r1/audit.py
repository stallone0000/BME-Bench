import sys
sys.path[:0]=['/tests','/workspace']
import acquire as ac
import numpy as np
import engine
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

def assert_rejected(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('invalid replay accepted')

def audit(seed):
    ac.SEED = seed
    records=[]
    for i in range(ac.COUNT//ac.STEPS):
        rows=ac.series(i)
        inputs = np.stack([raw['load'] for raw,_,_ in rows])
        assert abs(np.linalg.det(inputs[:2]))>.94
        coeff = np.stack([truth[-2] for _,truth,_ in rows])
        gain = np.linalg.solve(inputs[:2],coeff[:2,16:])
        assert abs(gain).max()<=1.05
        assert np.max(abs(inputs@gain-coeff[:,16:]))<1e-12
        state = engine.Sequence()
        for j,(raw,truth,diag) in enumerate(rows):
            v,f,k=(raw[key] for key in ('V','F','K'))
            s,r,t,p,e,tri,w,obj,c,bias = truth
            frame = state.frame(raw)
            assert frame['past_load'].shape==(j,2) and frame['past_coeff'].shape==(j,22)
            assert np.array_equal(frame['past_coeff'],coeff[:j])
            assert len(f)==2*len(v)-4 and len(e)==3*len(v)-6
            assert .7<=s<=1.4 and abs(bias).max()<=.85 and abs(c[:16]).max()<=1.1
            z,_,_=ac.render(p,f,k)
            assert np.all((raw['depth']>0)<=raw['mask']) and np.all(raw['mask']<=(z>0))
            yy,xx=np.nonzero(z)
            xyz=np.einsum('ij,ijk->ik',w,p[tri])
            uv=xyz@k.T
            np.testing.assert_allclose(uv[:,:2]/uv[:,2:],np.c_[xx,yy],atol=1e-9)
            np.testing.assert_allclose(xyz[:,2],z[z>0],atol=1e-10)
            support = norm(raw['local'][:,:,10:],axis=(1,2))>0
            assert not support[raw['material'][:,0]>=-.42].any()
            visible=support[tri[raw['mask'][z>0]]].any(1).sum()
            assert (j<2)==bool(visible)
            initial = (s,r,t)
            _,rot,q = engine.reconstruct(frame,initial,(s,np.zeros(3),np.zeros(3),c[:6],c[6:]))
            residual = (p-q)@r
            for axis in range(3):
                a = 6*raw['material'][:,axis]
                design = np.stack([np.sin(a),np.cos(a)],axis=1)
                fit = np.linalg.lstsq(design,residual[:,axis],rcond=None)[0]
                assert abs(norm(fit)-.055)<1e-11
                assert abs(residual[:,axis]-design@fit).max()<1e-10
            vals,_ = ac.measure(raw,truth,initial,(s,r,p),0.)
            assert np.max(vals[1:])<1.e-10
            det = ac.fan(p,f)/ac.fan(v,f)
            assert ac.safety(v,f,q,rot,e)
            records.append([*diag,visible,det.min(),det.max(),np.max(norm(residual,axis=1))])
            if i==0 and j==0:
                assert_rejected(state.frame,rows[1][0])
                packed = np.r_[1,np.arange(800),np.ones(800),1,np.zeros(28)]
                engine.replay(frame,packed)
                for where,val in [(0,np.nan),(6,len(v)),(10,1.25),(-1,4.1),(-29,.1)]:
                    altered=packed.copy()
                    altered[where]=val
                    assert_rejected(engine.replay,frame,altered)
                altered=packed.copy()
                altered[1:801]=0
                assert_rejected(engine.replay,frame,altered)
                assert_rejected(engine.replay,frame,packed[:-1])
                # A reflected mesh preserves edges yet reverses the signed fan.
                flip = np.diag([-1.,1.,1.])
                reflected = v@flip+t
                assert not ac.safety(v,f,reflected,np.eye(3),e)
                assert np.allclose(ac.fan(reflected,f)/ac.fan(v,f),-1)
            state.commit(raw,c)
    print('seed',seed,'passed',len(records),'frames')
    print('joint hits, metric anchor, smallest singular value, depths, retry, exposed bed pixels, min J, max J, max residual')
    print('lo',np.min(records,0).tolist())
    print('hi',np.max(records,0).tolist())
for seed in sys.argv[1:]:
    audit(int(seed))
