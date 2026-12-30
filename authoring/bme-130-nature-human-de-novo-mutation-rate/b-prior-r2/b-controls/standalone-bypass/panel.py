import numpy as np
def run(p):
    local=np.where(p.alt<0,.5,(p.alt==1)^p.phase)
    q=np.eye(13)[np.zeros_like(p.depth[:,2:])]
    return local,np.vstack([local[:1]*0,abs(np.diff(local,axis=0))]),q
