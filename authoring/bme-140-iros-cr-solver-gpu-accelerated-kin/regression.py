import numpy as np
from physics import respond, geometry, swept
from fixtures import case_at
from arm.tdcr_robot import TDCRRobot as Model
from arm.tracking import Linearization
rng = np.random.default_rng(72913)
q=rng.uniform(-1,1,(12,4,2))
q[0]=0
q[1]=1e-9
q[2,0]=[np.pi/2,0]
t=Model.forward_kinematics(q)
p,r=geometry(q)
np.testing.assert_allclose(t[...,:3,3],p,atol=1e-10,rtol=0)
np.testing.assert_allclose(t[...,-1,:3,:3],r,atol=1e-12,rtol=0)
np.testing.assert_allclose(p[2,9],[70/np.pi,0,70/np.pi],atol=1e-12)
np.testing.assert_allclose(p[0,-1],[0,0,140],atol=1e-12)
cable=Model.calculate_tendon_lengths(q)
np.testing.assert_allclose(cable[2,0,0],35-2.4*np.pi/2,atol=1e-12)
rel=np.array([[[-3.,1.,0],[2.,1.,0],[2.,1.,0]]])
np.testing.assert_allclose(swept(rel),[[1.,np.sqrt(5.)]],atol=1e-12)
for i in (0,4,11):
    c,x=case_at(i,74293,True)
    ramp=np.linspace(c['start'],c['goal'],33)
    np.testing.assert_allclose(Model.respond(ramp,c),respond(ramp,c),rtol=0,atol=1e-12)
    y=x+.01*rng.normal(size=x.shape)
    z=rng.normal(size=x.shape)
    z[[0,-1]]=0
    prob=Linearization(c)
    _,h,grad=prob.system(y,20.,.6)
    eps=1e-7
    def energy(y):
        return prob.system(y,20.,.6,with_jac=False)/2
    ref=(energy(y+eps*z)-energy(y-eps*z))/(2*eps)
    calculated=grad@z[1:-1].ravel()
    print('directional derivative',i,calculated,ref)
    np.testing.assert_allclose(calculated,ref,rtol=2e-6)
print('kinematics, calibration, tendons, swept distance and derivatives passed')
