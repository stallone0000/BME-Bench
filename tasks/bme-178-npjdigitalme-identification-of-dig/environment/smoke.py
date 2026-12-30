import numpy as np
from engine import phantom, predict
from evaluateModel import fit

p,x=phantom()
case=dict(motion=np.ones(12),base=p,init=x,load=dict(HR=1.02,R_PA=1.01,R_SA=0.99),
          time=np.broadcast_to(np.linspace(5.,92.,24),(12,24)).copy(),
          value=np.zeros((12,24)),sigma=np.ones(12),modes=np.zeros((12,24,3)))
z=np.asarray(fit(case))
assert z.shape==(11,) and np.isfinite(z).all()
s,y=predict(case,z)
assert s.shape==(192,15) and y.shape==(192,16)
print("Interface OK")
