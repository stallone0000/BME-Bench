"""Independent private check on a new center, using dense inclusive risk sets."""
import numpy as np
from scipy.optimize import minimize_scalar
from survival import restore_joint, CoxLoss
from backbone import MultimodalSurvivalLearner
from regimes import draw, metrics, reference

net = MultimodalSurvivalLearner()
c,l,x,z,fault,labels,r = draw('coverage', 59189174, net)
y = restore_joint(c,l,x)
s = net.scores(y[:1024])
b,h = CoxLoss().calibrate(s,labels)
def dense(a):
    evt,t = labels.T
    inc = (t[None,:]>=t[evt>0,None]).astype(float)
    def loss(b):
        return np.mean(np.log(inc@np.exp(a*b))-b*a[evt>0])
    opt = minimize_scalar(loss, bounds=(.25,2.), method='bounded',options={'xatol':1e-11})
    v = min([.25,opt.x,2.], key=loss)
    increment = 1/(inc@np.exp(v*a))
    return v,np.array([increment[t[evt>0]<=k].sum() for k in [12,36,60]])
for a in (r,s):
    d,g = dense(a)
    f,u = reference(a,labels)
    np.testing.assert_allclose([d,*g],[f,*u],atol=1e-6,rtol=0)
B,H = reference(r,labels)
for mask in [fault,~fault]:
    assert np.any(mask & np.isfinite(x))
res = [np.abs(z-y)[np.isfinite(x)&mask].mean() for mask in [~fault,fault]]
pairs = []
for i in np.flatnonzero(labels[:,0]):
    j = np.flatnonzero(labels[:,1] > labels[i,1])
    pairs.extend(.25*(np.sign(s[i]-s[j])-np.sign(r[i]-r[j]))**2)
res.append(np.mean(pairs))
z0,y0 = z[1024:],y[1024:]
sr,sy = net.scores(z0),net.scores(y0)
cost = []
for k in range(3):
    e = np.exp(-np.exp(b*sy)*h[k])-np.exp(-np.exp(B*sr)*H[k])
    cost.append(np.mean(np.where((k==0)&(e>0)|(k==2)&(e<0),2,1)*abs(e)))
res.append(np.mean(cost))
change = []
for m in range(3):
    obs = np.isfinite(y0).any(2)
    keep = obs[:,m] & np.delete(obs,m,axis=1).any(1)
    def delta(data,baseline):
        selected = data[keep].copy()
        selected[:,m,:]=np.nan
        return baseline[keep]-net.scores(selected)
    change.append(np.mean(abs(b*delta(y0,sy)-B*delta(z0,sr))))
res.append(np.mean(change))
np.testing.assert_allclose(res,metrics(net,z,y,fault,labels,r,s,b,h),rtol=0,atol=1e-12)
np.testing.assert_array_equal(metrics(net,z,z,fault,labels,r,r,B,H),np.zeros(5))
print('Dense Cox reference, all five metrics and zero-error identity passed',res)
