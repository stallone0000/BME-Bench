import sys
import runpy
sys.path[:0]=['/tests','/workspace']
from experiment import batch as generate
import numpy as np
import core.roi_fit as solver
import pipeline
data, (a,p,c,m) = generate(5,0)
qfun = runpy.run_path('/original/models_windkessel.py')['windkessel_outflow_from_r_tau']
cfun = runpy.run_path('/original/models_tracer.py')['tracer_update']
pipeline.fit_scan = lambda *args: p
pipeline.recover_input = lambda *args: a
result = pipeline.report(data)
t = np.arange(60)*data['dt']
residual=[]
for b in range(5):
    for i in range(32):
        F,V,tau,A,d,s,h=p[b,i]
        z=np.arange(60)-d
        u=A*((1-s)*np.interp(z,np.arange(60),a[b],left=0)+s*np.interp(z-data['lag'][b,i],np.arange(60),a[b],left=0))
        for k,r in enumerate(data['reset']):
            q=qfun(t,F/60,1.,tau,F/60*r)
            ref=cfun(q,u,V,F/60,data['dt'],.02)
            residual.append(np.max(abs(ref-result['states'][b,i,k])))
assert max(residual)<1e-12
print('upstream scalar replay',len(residual),max(residual))
print('independent replay deviations',np.max(abs(result['states']-c)),np.max(abs(result['maps']-m)))
x,_=solver._anchors(data)
x=solver._bounds(x)
x[:,:,3]=p[:,:,4]
pred,J=solver._response(x,a,data)
err=[]
for i in range(10):
    d=np.zeros_like(x)
    d[:,:,i]=1.e-7
    test=(solver._response(x+d,a,data)[0]-solver._response(x-d,a,data)[0])/2e-7
    err.append(float(np.max(abs(test-J[:,:,i]))))
print('sensitivity errors',err)
assert max(err)<1e-6
y,psf=solver._spatial(data)
w=np.isfinite(y).astype(float)
r=np.nan_to_num(y-solver._project(pred,psf))
reg=np.ones(10)*.1
valid=w.astype(bool)
groups=w.reshape(*w.shape[:2],-1,3)
reject=np.random.default_rng(923).random(groups.shape[:-1])
def project(z):
    avg=(z*w).reshape(groups.shape).sum(-1)/groups.sum(-1).clip(1)
    return z-(reject*avg).repeat(3,-1)
dx=solver._linear(J,*solver._normal(w,project(r),psf),x*0,reg,0.,psf,valid,reject)
res=solver._project(np.einsum('brk,brkn->brn',dx,J),psf)-r
grad=solver._normal(w,project(res),psf)[0]
mx=np.max(abs((J@grad[...,None])[...,0]+dx*reg))
print('normal equation residual',mx)
assert mx<1e-10

# A longer relaxation and early input exercise the active floor after frame
# zero, where the unclamped discharge has nonzero tau sensitivity.
x[...,1] = np.log(35)
early = np.ones_like(a)
early[:,0] = 0
data['dt'] = np.array(.25)
x[...,3] = .15
pred,J = solver._response(x,early,data)
delta = np.zeros_like(x)
delta[...,1] = 1e-5
diff = (solver._response(x+delta,early,data)[0]-solver._response(x-delta,early,data)[0])/2e-5
error = abs(diff-J[:,:,1]).max()
print('active floor sensitivity error',error)
assert error < 1e-7
for ratio in (1e-4,1e4):
    data['prior'][...,:2] = ratio
    est = solver._unpack(x,data)
    assert (est >= [3,.18,2,.25,0,0,0]).all()
    assert (est <= [140,13,40,2.5,7,1,.4]).all()
    np.testing.assert_allclose(60*est[...,1]/est[...,0], np.exp(x[...,0]),rtol=1e-14)
print('both flow-volume projection endpoints passed')
