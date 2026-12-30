"""Independent boundary checks for the metric implementation and patched plan code."""
import numpy as np
from quality import pull,det,targets,coverage
from evaluation.evaluate import evaluate_tumor_model
from preprocessing.norm_ss_coregistration import affine_pre_to_post_mm

s=(11,11,11)
h=np.array([3.,4.,5.])
p=np.moveaxis(np.indices(s),0,-1)*h
centre=np.array([5,5,5])*h
d=np.linalg.norm(p-centre,axis=-1)
core=d==0
brain=np.ones(s,bool)
brain[0]=False
r=np.array([np.where(core,.5,0),np.zeros(s)])
# Equal score everywhere on the available margin, plus sparse fallback with ties.
for scores in [np.where(core,1,.25),np.where(core,1,np.where((d==5),.6,0))]:
    scores=(scores*brain).astype('f')
    plans,c=evaluate_tumor_model(core,brain,scores,h,r)
    assert np.array_equal(plans[0],(d<=15)&brain)
    assert np.array_equal(plans,targets(dict(baseline=core,brain=brain,scores=scores,spacing=h)))
    assert np.array_equal(c,coverage(plans,r))
    assert c.min()==1
    if scores[1,0,0]>0:
        assert plans[1,-1,-1,-1] and not plans[1,1,0,0]
u=p*np.array([.2,-.1,.25])
np.testing.assert_allclose(det(u,h),1.2*.9*1.25,atol=1e-13)
q=np.broadcast_to(h*np.array([.25,-.75,1.5]),p.shape)
for i in range(3):
    np.testing.assert_allclose(pull(p[...,i],q,h),(p[...,i]+q[...,i]).clip(0,h[i]*10))
A=np.array([[1.,.15,0],[.25,1.,0],[0,0,.9]])
b=np.array([.1,.2,.3])
M=affine_pre_to_post_mm(np.r_[A.ravel(),b],centre)
np.testing.assert_allclose((M@np.r_[centre,1])[:3],centre+b)
print('PASS: 15 mm boundary, ties, sparse expansion, empty mass, physical derivatives, interpolation, border extension, affine centre')
