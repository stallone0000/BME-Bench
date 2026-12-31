import numpy as np
from score import evaluate
from phantom import scene
from arm import camera,STEP,ACC,HOME
from solverSimulator import Replay
from scipy.spatial.transform import Rotation
rng=np.random.default_rng(13)
obs,f,n=scene(3,2,985)
q=HOME+STEP*rng.normal(size=(len(f),6))
m,checks=evaluate(q,obs,f,n)
T=camera(q)
x,z,p=T[:,:3,0],T[:,:3,2],T[:,:3,3]
r=f-p
d=np.linalg.norm(r,axis=1)
b=(r*z).sum(1)/d
a=np.abs(x[:,2])
e=d-.110
L=np.linalg.norm((p-.045*z)-(f+.155*n),axis=1)
O=1-b+.5*a
def H(s,t):
    return np.where(abs(s)<=t,.5*s*s,t*(abs(s)-.5*t))
loss=1000*(15*H(L,.010)+30*H(O,.170)+25*H(e,.020))
acc=np.diff(np.vstack([HOME,HOME,q]),n=2,axis=0)/ACC
expected=np.array([np.mean(np.degrees(np.arccos(b))),np.mean((e*1000)**2),np.mean(np.degrees(np.arcsin(a))**2),np.mean(acc**2),np.mean(loss)])
np.testing.assert_allclose(m,expected,atol=1e-11,rtol=1e-11)
for i,j in enumerate([1,2,3,4]):
    fraction=j/4
    sub=q*fraction+np.vstack((HOME,q[:-1]))*(1-fraction)
    pos=camera(sub)[:,:3,3]
    low,high=obs['box']
    inside=((low<pos)&(pos<high)).all(1)
    if inside.any():assert checks['box']>0
print('independent vector equations verified',m)
