import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d as blur
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize

def extract(record):
    outputs=[]
    for tag in ('e','r'):
        y=record[tag+'_value']
        sd=record[tag+'_sd']
        a=record[tag+'_basis']
        w0=record[tag+'_valid']/sd**2
        w=w0
        for k in range(10):
            cov=np.linalg.inv((a.T[None]*w[:,None])@a+1e-7*np.eye(3))
            b=(cov@((w*y)@a)[:,:,None])[:,:,0]
            z=abs((y-b@a.T)/sd)
            if k<6:
                w=w0/np.maximum(1,z/1.5)
            else:
                w=w0*np.maximum(0,1-(z/4.685)**2)**2
        weight=1/cov[:,0,0]
        weight[(w>0).sum(axis=1)<5]=0
        outputs.append((b[:,0],weight))
    return outputs

def reconstruct(data):
    (e,we),(r,wr)=data
    n=len(e)
    t=np.arange(n)
    ft=t[::2]
    grid=np.linspace(0,n-2,5)
    # Register matched-band derivatives, discount missing observations.
    def fill(x,w):
        p=np.flatnonzero(w>0)
        return np.interp(np.arange(len(x)),p,x[p])
    sm=blur(fill(e,we),np.hypot(2.6,2.0))
    sr=np.gradient(blur(fill(r,wr),1.0))*.5
    support=blur((we>0).astype(float),3.4)
    quality=blur((wr>0).astype(float),1.)
    def cost(d):
        v=ft+np.interp(ft,grid,d)+.5
        z=(np.interp(v,t,sm)-sr)/.04
        w=np.interp(v,t,support)**4*quality**4
        return np.sum(w*np.log1p(z*z))+.08*np.sum(d*d)
    d=minimize(cost,np.zeros(5),bounds=[(-5,5)]*5,method='Powell',tol=1e-4).x
    # Joint minimum-variance estimate with exposure and smoothness.
    k=blur(np.eye(21)[10],2.6)
    H=sp.csr_matrix((np.tile(k,n),np.clip(t[:,None]+np.arange(-10,11),0,n-1).ravel(),21*np.arange(n+1)),shape=(n,n))
    v=np.clip(ft+np.interp(ft,grid,d),0,n-1.00001)
    j=v.astype(int)
    R=sp.diags(1-v+j)@H[j]+sp.diags(v-j)@H[j+1]
    D=sp.diags([-1.,1.],[0,1],shape=(n-1,n))
    J=sp.diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n))
    L=D.T@sp.diags(we[1:])
    M=R.T@sp.diags(wr)
    x=spsolve((L@D+M@R+J.T@J/.023**2+sp.eye(n)*.1).tocsc(),L@e[1:]+M@r)
    from scipy.ndimage import gaussian_filter1d
    x = (x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest'), d
