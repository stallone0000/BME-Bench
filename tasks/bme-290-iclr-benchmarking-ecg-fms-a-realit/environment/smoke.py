import numpy as np
from pipeline import restore
from probe import frozen, measure

h = np.vstack(([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1]] @
               np.array([[1.,0,0],[.5,np.sqrt(.75),0]]),
               np.stack([np.linspace(-1,1,6),np.zeros(6),-np.ones(6)],axis=1)))
r = np.arange(55,990,84)
z = sum(np.exp(-.5*((np.arange(1000)-i)/1.6)**2) for i in r)
x = (z[:,None]*np.array([.6,.8,.1]))@h.T
x[42:65,4] = np.nan
base, heart = restore(x,h,r)
result = measure(frozen(),[heart@h.T])
assert result.shape == (1,5) and np.isfinite(result).all()
print("Interface OK")
