"""Independent reconstruction CLI, using only the acquisition npz."""
import sys
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def reconstruct(y,sens,shot,nav,noise,nav_noise):
    h,w = shot.shape
    yy,xx = np.mgrid[:h,:w]
    B = np.stack([np.ones_like(yy), -2*np.pi*(yy-h//2)/h,-2*np.pi*(xx-w//2)/w],-1)
    core = np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
    phase = np.zeros((len(nav),3))
    for j in range(1,len(nav)):
        v = (nav[j]*y[core].conj()).sum(-1)
        weight = np.sqrt(abs(v))
        phase[j] = np.linalg.lstsq((B[core]*weight[...,None]).reshape(-1,3),
                                    (np.angle(v)*weight).ravel(),rcond=None)[0]
    d = np.exp(-1j*(B*phase[shot]).sum(-1))[...,None]
    def adj(k):
        z = np.fft.ifft2(np.fft.ifftshift(k,axes=(0,1)),norm='ortho',axes=(0,1))
        return (sens.conj()*z).sum(-1).ravel()
    def gram(x):
        k = np.fft.fftshift(np.fft.fft2(sens*x.reshape(h,w,1),axes=(0,1),norm='ortho'),axes=(0,1))
        return adj(k*(shot>=0)[...,None])+.018*x
    op = LinearOperator((h*w,h*w),matvec=gram,dtype='D')
    x,_ = cg(op,adj(y*d),rtol=1.e-6,maxiter=60)
    return x.reshape(h,w),phase


if __name__=='__main__':
    with np.load(sys.argv[1]) as train:
        frames = [reconstruct(train['y'][i],train['sens'],train['shot'][i],
                              train['nav'][i],train['noise'][i],train['nav_noise'][i])
                  for i in range(len(train['times']))]
    x,p = map(np.stack,zip(*frames))
    np.savez(sys.argv[2],image=x,p=p)
