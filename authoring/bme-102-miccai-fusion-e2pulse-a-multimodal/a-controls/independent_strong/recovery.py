import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix,eye,vstack
from scipy.sparse.linalg import spsolve

def extract(record):
    result=[]
    for tag in ('e','r'):
        a,x,s,m=[record[tag+'_'+k] for k in ('basis','value','sd','valid')]
        w=m/s**2
        for _ in range(9):
            atw=a.T*w[:,None,:]
            cov=np.linalg.inv(atw@a+1e-7*np.eye(3))
            est=(cov@atw@x[:,:,None])[:,:,0]
            z=(est@a.T-x)/s
            w=m/s**2/(1+(z/2.5)**2)
        ok=m.sum(1)>=5
        v=np.interp(np.arange(len(x)),np.where(ok)[0],est[ok,0])
        result.append((v,ok/np.sqrt(cov[:,0,0])))
    return result

def reconstruct(measurements):
    (e,we),(r,wr)=measurements
    n=len(e)
    t=np.arange(n)
    f=t[::2]
    basis=np.stack([np.interp(f,np.linspace(0,n-2,5),row) for row in np.eye(5)],1)
    blur=lambda a:gaussian_filter1d(a,2.6,axis=0,radius=10,mode='nearest')
    # Eliminate integration drift using short window increments.
    proxy=blur(np.cumsum(e))
    def residual(d):
        diff=np.interp(f+basis@d,t,proxy)-r
        return np.concatenate([(diff[k:]-diff[:-k])*((wr[k:]*wr[:-k])>0) for k in (2,5,9)])
    d=least_squares(residual,np.zeros(5),bounds=(-5,5),loss='soft_l1',f_scale=.09).x
    g=csr_matrix(blur(np.eye(n)))
    ident=eye(n,format='csr')
    delta=ident[1:]-ident[:-1]
    curvature=delta[1:]-delta[:-1]
    prior=45*(curvature[1:]-curvature[:-1])
    u=np.clip(f+basis@d,0,n-1)
    j=np.minimum(u.astype(int),n-2)
    h=g[j].multiply((1-(u-j))[:,None])+g[j+1].multiply((u-j)[:,None])
    design=vstack([delta,h]).tocsr()
    obs=np.r_[e[1:],r]
    inv=np.r_[we[1:],wr]
    weight=inv**2
    for _ in range(5):
        at=design.T.multiply(weight)
        x=spsolve((at@design+prior.T@prior).tocsc(),at@obs)
        weight=inv**2/np.sqrt(1+((design@x-obs)*inv/2.5)**2)
    x=(x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]),blur(x),d
