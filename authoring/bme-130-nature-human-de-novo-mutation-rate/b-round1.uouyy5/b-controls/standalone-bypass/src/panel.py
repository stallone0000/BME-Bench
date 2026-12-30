import numpy as np
def run(raw):
    y=np.where(raw.alt<0,.5,raw.alt!=raw.phase[:,None])
    x=np.zeros_like(y)
    x[1:]=abs(np.diff(y,axis=0))
    return y,x,np.eye(13)[np.zeros(raw.valid.shape,int)]
