import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

def separate(record,k,robust):
    a,y,s,mask = [record[k+'_'+field] for field in ('basis','value','sd','valid')]
    precision = mask/s**2
    for c in ([10,6,4,3,3,3,3,None] if robust else [None]):
        atw = a.T[None]*precision[:,None]
        cov = np.linalg.inv(atw@a+1e-8*np.eye(3))
        coef = (cov@atw@y[:,:,None]).squeeze(-1)
        if c:
            z = (y-coef@a.T)/s
            precision = mask/s**2/(1+(z/c)**2)
    w = np.where(mask.sum(1)>=4,1/cov[:,0,0],0)
    good = np.flatnonzero(w>0)
    return np.interp(np.arange(len(y)),good,coef[good,0]),w

def solve(pair):
    (e,we),(r,wr)=pair
    n=len(e)
    t=np.arange(n)
    f=t[::2]
    knots=np.linspace(0,n-2,5)
    gauss=lambda x:gaussian_filter1d(x,2.6,mode='nearest',axis=0)
    # Use short integral differences to suppress event baseline drift.
    cum=gauss(np.cumsum(e))
    spans=(2,4,6,8,10)
    bad=np.cumsum(we==0)
    def mismatch(d):
        mapped=f+np.interp(f,knots,d)
        residual=r-np.interp(mapped,t,cum)
        pieces=[]
        for k in spans:
            clear = bad[np.minimum(f[k:]+9,n-1)]==bad[np.maximum(f[:-k]-9,0)]
            mask = clear & (wr[k:]>0) & (wr[:-k]>0)
            pieces.append((residual[k:]-residual[:-k])[mask])
        return np.concatenate(pieces)
    d=least_squares(mismatch,np.zeros(5),bounds=(-5,5),loss='soft_l1',f_scale=.04).x
    d=least_squares(mismatch,d,bounds=(-5,5),loss='cauchy',f_scale=.035).x
    D=sp.diags([-1.,1.],[0,1],shape=(n-1,n))
    H=sp.csr_matrix(gauss(np.eye(n)))
    mapped=np.clip(f+np.interp(f,knots,d),0,n-1)
    frac=mapped%1
    R=sp.diags(1-frac)@H[np.floor(mapped).astype(int)]+sp.diags(frac)@H[np.ceil(mapped).astype(int)]
    A=sp.vstack([D,R],format='csr')
    b=np.r_[e[1:],r]
    w=np.r_[we[1:],wr]
    J=sp.diags([-1,3,-3,1],[0,1,2,3],shape=(n-3,n))
    penalty=J.T@J/.017**2+sp.eye(n)*.01
    weights=w
    for _ in range(6):
        P=A.T@sp.diags(weights)
        y=spsolve(P@A+penalty,P@b)
        weights=w/np.maximum(1,abs(A@y-b)*np.sqrt(w)/2.5)
    y=(y-y.mean())/y.std()
    return np.diff(y,prepend=y[0]),gauss(y),d
