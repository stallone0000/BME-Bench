import numpy as np
path='/out/smoke_scan.npz'
d=dict(np.load(path))
n=len(d["angles"])
d.update(soft=np.zeros(n,'f'),scatter=np.zeros(n,'f'),invalid=np.zeros_like(d['projections'],bool),
         retain=np.zeros((n,2),'f'),mix=np.zeros(2,'f'),gauge=np.zeros((n,8),'f'),monitor=np.ones((n,7),'f'))
d['projections']*=np.float32(.79)
np.savez(path,**d)
