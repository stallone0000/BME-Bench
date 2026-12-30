from scipy.sparse.linalg import LinearOperator,cg

class Prior:
    def __init__(self,scan):
        s=scan['sens'].astype(complex)
        h,w,c=s.shape
        B=scan['shared']['B']
        p=scan['shared']['motion'][scan['echo']]
        shot=scan['shot']
        y=scan['y']*np.exp(-1j*np.sum(B*p[shot],-1))[...,None]
        sig=scan['noise']
        base=(shot>=0)[...,None]*(sig.mean()/sig)**2
        weight=base
        def forward(x):
            return np.fft.fftshift(np.fft.fft2(x.reshape(h,w,1)*s,axes=(0,1),norm='ortho'),axes=(0,1))
        def adj(z):
            im=np.fft.ifft2(np.fft.ifftshift(z,axes=(0,1)),axes=(0,1),norm='ortho')
            return (s.conj()*im).sum(-1).ravel()
        x=np.zeros(h*w,complex)
        for k,cut in enumerate([20,9,5,4.5,4.5,4.5]):
            reg=2e-6+(40.*(abs(x)<.009) if k>=3 else 0.)
            op=LinearOperator((h*w,h*w),matvec=lambda v:adj(weight*forward(v))+reg*v,dtype=complex)
            x,info=cg(op,adj(weight*y),x0=x,rtol=1e-9,maxiter=80)
            residual=abs(forward(x)-y)/sig
            weight=base*np.where((shot>0)[...,None],np.minimum(1,cut/np.maximum(residual,1e-8))**2,1)
        self.z=x.reshape(h,w)
    def estimate(self,*args):
        return self.z
