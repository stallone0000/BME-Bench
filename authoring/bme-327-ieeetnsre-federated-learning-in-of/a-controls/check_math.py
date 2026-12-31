import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from fl_sim_client import Client
from fl_sim_server import Server
from cost_funcs import cost_l2,gradient_cost_l2
from phantom import N,T,anatomy,subject,calibration,rollout,PROFILES
rng=np.random.default_rng(4319)
p=PROFILES[7]
family=subject(rng,anatomy(rng),p)
s,r,y=calibration(rng,family,p,False)
f=s[0,:,:-1]
u=2*(r[0]-y[0])
model=rng.normal(size=(2,64))
direction=rng.normal(size=(2,64))
c=Client()
c.execute_training_loop(s[0],r[0],y[0],np.zeros_like(model))
np.testing.assert_allclose(c.V,u)
np.testing.assert_array_equal(c.F,f)
total,vel,effort=cost_l2(f,model,c.V,return_cost_func_comps=True)
np.testing.assert_allclose(vel,1e-6*((model@f-u[:,1:])**2).sum())
d=1e-5
fd=(cost_l2(f,model+d*direction,u)-cost_l2(f,model-d*direction,u))/(2*d)
np.testing.assert_allclose(fd,np.sum(direction*gradient_cost_l2(f,model,u,flatten=False)),rtol=1e-7)
ws=rng.normal(size=(8,2,64))
np.testing.assert_allclose(Server().execute_FL_loop(ws),ws.mean(axis=0))
v,intent,pos,r,signal=rollout(rng,family,p,model,ws)
np.testing.assert_allclose(np.diff(pos,axis=2),v/60,atol=1e-12)
np.testing.assert_allclose(intent[:,:,1:],2*(r-pos[:,:,:-1]))
for i in range(N):
    np.testing.assert_allclose(v[1,i],signal[1,i]@ws[i].T,atol=1e-12)
    np.testing.assert_allclose(cost_l2(signal[1,i].T,ws[i],intent[1,i].T,alphaD=0,alphaE=1),np.sum((v[1,i]-intent[1,i,1:])**2))
np.testing.assert_array_equal(signal[0,:,:p[6]+1],signal[1,:,:p[6]+1])
assert np.linalg.norm(signal[0,:,p[6]+1:]-signal[1,:,p[6]+1:])>.1
print('PASS: source labels, F/V timing, loss, directional gradient, aggregation, screen integration, command alignment, feedback onset, deployed residual')
