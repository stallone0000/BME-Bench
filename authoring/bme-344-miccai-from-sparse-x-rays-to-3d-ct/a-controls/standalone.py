"""Independent least-squares reconstruction callable on acquisition arrays."""
import numpy as np

def reconstruct(angles,blank,counts,scatter):
    y,x=np.mgrid[-11.5:12,-11.5:12].reshape(2,576)
    p=19.5+x*np.cos(angles[:,None])+y*np.sin(angles[:,None])
    m=np.maximum(1-abs(np.arange(40)[:,None]-p[:,None]),0).reshape(-1,576)
    paths=-np.log(np.clip(counts/blank-scatter,.002,1))/.183
    fit=np.linalg.solve(m.T@m+np.eye(576)*.8,m.T)
    v=fit@np.where(counts<0,0,paths).transpose(0,2,1).reshape(-1,24)
    return v.T.reshape(24,24,24).clip(0,2).astype('f'),np.zeros(counts.shape[:2],'f')
