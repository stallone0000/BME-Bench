"""Offline standalone complex Tikhonov SENSE CLI for NPZ inputs."""
import sys
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg

def solve(y,s,mask):
    shape=(len(y),*mask.shape)
    def fft(x,func):
        return np.fft.fftshift(func(np.fft.ifftshift(x,axes=(-2,-1)),norm='ortho'),axes=(-2,-1))
    def adj(k):
        return (s.conj()*fft(k,np.fft.ifft2)).sum(1).ravel()
    def mv(x):
        return adj(fft(x.reshape(shape)[:,None]*s,np.fft.fft2)*mask)+.015*x
    n=np.prod(shape)
    return cg(LinearOperator((n,n),matvec=mv,dtype=complex),adj(y),rtol=1e-6,maxiter=60)[0].reshape(shape)

if len(sys.argv)>1:
    a=np.load(sys.argv[1])
    np.save("image.npy",solve(a["y"],a["sens"],a["shot"]>=0))
else:
    k=np.zeros((1,2,8,8),complex)
    k[...,4,4]=1
    np.save("image.npy",solve(k,np.full_like(k,1/np.sqrt(2)),np.ones((8,8))))
