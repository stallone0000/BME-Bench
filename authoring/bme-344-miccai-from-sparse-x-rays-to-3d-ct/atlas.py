from phantom import anatomy
import numpy as np
x=np.stack([anatomy(np.random.default_rng(900000+i))[0].ravel() for i in range(1500)])
mean=x.mean(0)
x-=mean
x/=np.sqrt(len(x))
_,u=np.linalg.eigh(x@x.T)
m=u[:,-96:].T@x
std=np.sqrt(np.maximum((x*x).sum(0)-(m*m).sum(0),0))
np.vstack([mean,std,m]).astype('<f4').tofile('/workspace/stats.f32')
