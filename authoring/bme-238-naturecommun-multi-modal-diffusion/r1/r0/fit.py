import numpy as np
import torch
from scipy.optimize import nnls

def rows(x,y,c,d):
    for i in range(x.shape[1]*2):
        a,b,s=(x,y,c) if i<x.shape[1] else (y,x,d)
        z=np.exp(s*a[:,i%a.shape[1],None]*b)
        z/=z.mean(1,keepdims=True)
        m=(b*z).mean(1,keepdims=True)
        v=((b-m)**2*z).mean(1,keepdims=True)
        yield z,b,m,v

def refit(row,ids):
    z,b,m,v=row
    z,b=z[:,ids],b[:,ids]
    k=len(ids)
    A=np.vstack((z*(b-m),.74*z*((b-m)**2-v),np.ones(k)))
    target=np.zeros(len(A))
    target[-1]=1.
    w=nnls(A,target)[0]
    w=np.maximum(w,1.e-5)
    return w/w.sum()

def fit(rna,atac,c,d,mask):
    n=len(mask)
    out=np.zeros((2,n,n))
    for i,row in enumerate(rows(rna.numpy(),atac.numpy(),c,d)):
        h=i%n
        sel=mask[h] if i<n else mask[:,h]
        w=refit(row,np.flatnonzero(sel))
        if i<n: out[0,h,sel]=w
        else: out[1,sel,h]=w
    return torch.from_numpy(out)
