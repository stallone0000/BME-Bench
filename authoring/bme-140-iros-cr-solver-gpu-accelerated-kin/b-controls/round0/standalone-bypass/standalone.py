import numpy as np
import sys
with np.load(sys.argv[1]) as c:
    u=np.linspace(c['start'],c['goal'],33)
    w=c['lag'][...,None]
    x=(1-w)*u+w*np.vstack([u[:1],u[:-1]])
    np.savez('answer.npz',u=u,q=(c['gain']@x[...,None])[...,0]+c['bias'])
