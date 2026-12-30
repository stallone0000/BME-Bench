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
        result.append((v,ok/cov[:,0,0]))
    return result

"""Sensor separation and registration in calibrated units."""
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.sparse.linalg import splu


def diff(n, k):
    c = np.diff(np.eye(k+1),n=k,axis=0).ravel()
    return sp.diags(c,range(k+1),shape=(n-k,n),format='csr')


def rows(m,w):
    return m.multiply(w[:,None]).tocsr()


def reconstruct(data):
    (event, evw), (color, cw) = data
    n = len(event)
    t = np.arange(0,n,2)
    grid = np.linspace(0,n-2,5)
    basis = np.stack([np.interp(t,grid,row) for row in np.eye(5)],axis=1)
    # Discrete optical response including endpoint extension.
    h = gaussian_filter1d(np.eye(21)[10],2.6)
    taps = np.clip(np.arange(n)[:,None]+np.arange(-10,11),0,n-1)
    H = sp.csr_matrix((np.tile(h,n),taps.ravel(),np.arange(n+1)*21),shape=(n,n))
    D,Q,J = (diff(n,k) for k in (1,2,3))
    reg = (Q.T@Q/.10**2 + J.T@J/.021**2 + .12*sp.eye(n)).tocsc()
    d = np.zeros(5)
    ewt = evw[1:]
    rwt = cw
    # Profile the pulse out of the clock update. Allow broad residuals
    # until timing is close enough to distinguish phase from corruption.
    ref = np.zeros(n)
    weight = sp.diags(ref)
    for it in range(14):
        u = np.clip(t + basis@d,0,n-1.000001)
        left = u.astype(int)
        f = u-left
        R = rows(H[left],1-f) + rows(H[left+1],f)
        A = rows(D,ewt).T
        B = rows(R,rwt).T
        lu = splu((reg+weight+A@D+B@R).tocsc(),permc_spec='NATURAL')
        x = lu.solve(ref+A@event[1:]+B@color)
        er = event[1:]-D@x
        rr = color-R@x
        grad = ((H[left+1]-H[left])@x)[:,None]*basis
        grad[(u==0)|(u>=n-1.000001)] = 0
        cross = B@grad
        normal = grad.T@(rwt[:,None]*grad) - cross.T@lu.solve(cross)
        step = np.linalg.solve(normal+np.eye(5)*.3,grad.T@(rwt*rr)-.09*d)
        if it == 13:
            break
        d = np.clip(d+np.clip(step,-3,3),-5,5)
        if it>=2:
            ewt = evw[1:]/(1+(er**2*evw[1:]/16)**2)
            rwt = cw/(1+(rr**2*cw/16)**2)
    x = (x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest'), d
