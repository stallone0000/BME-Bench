import sys
sys.path[:0]=['/workspace','/tests']
from scans import *
from sampler import Sampler
from scipy.ndimage import gaussian_filter
sam=Sampler()
for k in [0,5,11]:
 a,x,d,c,H=next(exam(k))
 mask=a['mask']
 body=x>.025
 A=lambda v:linear(project(a,v),d)
 AT=lambda g:np.stack([m.T@u.ravel() for m,u in zip(a['rays'],linear(g,-d))]).reshape(x.shape)
 normal=AT(A(body)).clip(50)
 rms=lambda v: round(np.mean(v*v)**.5*1e6)
 for token,g in [(0,1.5),(1,1.5),(0,0.)]:
    for mode in range(5):
        out=x.copy()
        for j in range(5):
            error=sam.advance(out,mask,3,token,g)-x
            offset=(error-out).clip(0.)
            change=.5*offset[::-1]*body
            spill=AT(A(offset+change))/normal
            if mode:
                filt=lambda v:gaussian_filter(v,(0,mode,mode))
                spill=body*filt((offset+change)/filt(body*1.).clip(.08))
            out=(out-error+change-.85*spill*body).clip(0,2.5)*mask
        p=replay(a,x+error,d,c,np.ones((2,len(c))))[0]-H
        print(k,token,g,mode,rms(error[:,mask]),rms(np.diff(error[:,mask],axis=0)),rms(p),flush=True)
