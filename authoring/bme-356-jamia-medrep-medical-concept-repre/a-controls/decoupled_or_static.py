import numpy as np
from scipy.special import softmax

def summarize(self, features, adjacency, visits, tokens):
    return features.reshape(-1,10,24).astype(float)

def crosswalk(self, reference, external, pins):
    x,y = reference,external
    fixed = np.eye(10)[pins] * (pins>=0)[...,None]
    allowed = (pins<0)[...,None] & (fixed.sum(1)==0)[:,None,:]
    X,Y = x.mean(1),y.mean(1)
    x,y = x-X[:,None],y-Y[:,None]
    u,_,v = np.linalg.svd(Y.T@X+(y.transpose(0,2,1)@fixed@x).sum(0))
    z = y@(u@v)@x.transpose(0,2,1)
    return softmax(np.where(allowed,1.6*z,-1000),axis=2)*allowed+fixed
