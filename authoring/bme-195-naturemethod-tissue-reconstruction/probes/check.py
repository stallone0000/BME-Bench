"""Independent invariants for the release simulator and analytic readout."""
import sys
sys.path[:0]=['/workspace','/tests']
from hidden_regimes import Experiment, REGIMES, gate, deform
from models.model import Model
from models.engine import inputs, Section
from threadpoolctl import threadpool_limits
def close(a,b): np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
import numpy as np

def verify():
    rng=np.random.default_rng(4853)
    ex=Experiment(947,'oblique',0)
    r,b,c=ex.truth
    d=ex.data
    q=len(r)
    model=Model(d)
    coef=rng.uniform(-.07,.07,(2,4))
    close(model.inverse(deform(r,coef),coef)[0],r)
    axes=np.eye(2)*1e-6
    jac=np.stack([(deform(r+h,coef)-deform(r-h,coef))/2e-6 for h in axes],axis=2)
    close(np.linalg.det(jac),np.ones(q))
    for mat in [d['mix']]+[v['mix'] for v in ex.params]:
        close(mat.sum(0),np.ones(len(mat)))
        close(mat.sum(1),np.ones(len(mat)))
    wrong=r+.09
    cap=lambda j,p1,p2:ex.capture(j,[p1,p2])['count']
    for j in [0,1]:
        z=cap(j,r,b)
        assert np.array_equal(z,z.T) and not z.trace()
        assert z.min()>=0 and z.max()<=ex.params[j]['bins']
    assert cap(0,r,b).sum()>cap(0,wrong,b).sum()
    assert cap(1,r,b).sum()<cap(1,wrong,b).sum()
    assert cap(1,r,b).sum()>cap(1,r,b+.09).sum()
    print('area, inversion, mixing, occupancy bounds, both aim responses and irreversible depletion OK')
    aims=[]
    caps=[]
    def predict(t,state):
        if t in (7,4):
            caps.append(ex.capture(len(caps),aims))
        out=model(inputs(d,t,state,caps))
        if t==8:
            from scipy.spatial.distance import cdist
            def covariance(y):
                z=np.vstack((d['anchor'],y))@d['warp']
                sq=cdist(z,z,'sqeuclidean')
                return model.context['fixed']+sum(v*v*np.exp(-.5*sq/l**2)
                      for v,l in zip(d['amp'],d['scales']))
            v=rng.standard_normal(r.shape)
            v/=np.linalg.norm(v)
            dotK=(covariance(out+1.e-6*v)-covariance(out-1.e-6*v))/2.e-6
            T=np.linalg.solve(covariance(out),dotK)
            direct=.5*d['x'].shape[1]*np.trace(T@T)
            calc=v.ravel()@model.information@v.ravel()
            np.testing.assert_allclose(direct,calc,rtol=1e-7)
            print('Fisher trace',direct,calc)
        if t in (8,5):
            aims.append(out.copy())
        if t in (7,4):
            vec=np.r_[b.ravel(),(r if t==7 else c).ravel(),rng.normal(0,.01,q),
                      np.ravel(model.coeff)/.15]
            cost=lambda x:model.joint(model.context,caps,x)
            _,grad=cost(vec)
            ratios=[]
            for _ in range(15):
                v=rng.standard_normal(len(vec))
                v/=np.linalg.norm(v)
                num=(cost(vec+1e-6*v)[0]-cost(vec-1e-6*v)[0])/2e-6
                exact=grad@v
                ratios.append(abs(num-exact)/max(1,abs(exact)))
            print('joint captures',len(caps),'max relative directional error',max(ratios))
            assert max(ratios)<1e-5
        return out
    trace,final=Section(d,predict).run()
    close(final,model.r)
    print('terminal replay OK')
with threadpool_limits(1):
    verify()
