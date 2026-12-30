from scipy.sparse.linalg import LinearOperator,cg
from scipy.ndimage import gaussian_filter,binary_dilation
def solve(v):
    y=v['shared'][v['echo']]
    h,w,c=y.shape
    s=v['sens'].astype(complex)
    def F(x): return np.fft.fftshift(np.fft.fft2(x.reshape(h,w,1)*s,axes=(0,1),norm='ortho'),axes=(0,1))
    def A(k): return (np.fft.ifft2(np.fft.ifftshift(k,axes=(0,1)),axes=(0,1),norm='ortho')*s.conj()).sum(-1).ravel()
    sd=v['noise']
    base=(v['shot']>=0)[...,None]*(sd.min()/sd)**2
    wt=base
    x=None
    for floor in [.03,.012,.005,.002,.0006,0,0]:
        op=LinearOperator((h*w,h*w),matvec=lambda a:A(wt*F(a))+.00001*a,dtype=complex)
        x,_=cg(op,A(wt*y),x0=x,maxiter=45,rtol=1e-7)
        wt=base/(1+(abs(F(x)-y)/(floor+4.6*sd))**6)
    return x.reshape(h,w)
class Prior:
    def __init__(self,v): self.v=v
    def estimate(self,image,k,band,sigma,*args):
        shared=self.v['shared']
        if 'images' not in shared:
            t=self.v['train']
            Z=np.stack([solve(dict(shared=shared,echo=e,shot=t['shot'][e],noise=t['noise'][e],sens=t['sens'])) for e in range(4)])
            Z*=binary_dilation(abs(Z[0])>.016)
            mag=abs(Z)
            decay=np.log(np.maximum(mag[0],.001)/np.maximum(mag[3],.001))
            smooth=gaussian_filter(decay,.8)
            delta=(smooth-decay)*.35*np.exp(-((smooth-decay)/.014)**2)
            Z[0]*=np.exp(delta/2)
            Z[3]*=np.exp(-delta/2)
            shared['images']=Z
        return shared['images'][self.v['echo']]
