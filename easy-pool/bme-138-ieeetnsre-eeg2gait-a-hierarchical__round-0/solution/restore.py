# Joint robust trajectory estimator, with frame-local nuisance elimination.
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

n = len(eeg)
y = np.nan_to_num(eeg)/sigma
observed = np.isfinite(eeg)
basis = lead/sigma[:,None]
change = gradient/sigma[:,None]
junk = nuisance/sigma[:,None]
harm = np.arange(1,4)
orders = np.repeat(harm,2)

def solve(a,b):
    return np.linalg.solve(a,b[...,None])[...,0]

def wave(state):
    theta = state[:,:2,None]*harm
    uv = np.stack([np.cos(theta),np.sin(theta)],axis=-1).reshape(n,2,6)
    scale = state[:,2:4,None]
    ds = np.stack([-np.sin(theta),np.cos(theta)],axis=-1).reshape(n,2,6)
    return (uv*scale).reshape(n,12), ds*scale*orders, uv

def initial():
    matrix = np.column_stack([basis,junk])
    w = observed.astype(float)
    for k in range(6):
        at = matrix.T*w[:,None,:]
        est = solve(at@matrix + np.diag([5.]*12+[.025]*8),
                    (at@y[...,None])[...,0])
        residual = y-est@matrix.T
        w = observed/np.maximum(1,abs(residual)/(2.6 if k<2 else 1.5))
    # Low harmonics give an unambiguous local coordinate.
    pairs = est[:,:12].reshape(n,2,6)
    carrier = 2*np.pi*1.06*np.arange(n)/100
    q = (pairs[:,:,0]+1j*pairs[:,:,1])*np.exp(-1j*carrier[:,None])
    q /= np.maximum(1,abs(q))
    center = gaussian_filter1d(q[:,0]-q[:,1],14)
    phi = np.unwrap(np.angle(center))+carrier
    angle = np.column_stack([phi,phi+np.pi])
    return np.column_stack([angle,np.ones((n,2)),np.zeros((n,2))]),est[:,12:]

def fit_path(h,rhs,x,strength):
    # Block-diagonal information plus natural fourth differences.
    a = np.zeros((25,n*6))
    for k in range(6):
        a[k].reshape(n,6)[:,:6-k] = np.diagonal(h,offset=k,axis1=1,axis2=2)
    d4 = np.diff(x,n=4,axis=0)*strength
    diff = [1,-4,6,-4,1]
    for j,c in enumerate(diff):
        rhs[j:j+n-4] -= c*d4
        for k,b in enumerate(diff[j:]):
            a[6*k].reshape(n,6)[j:j+n-4] += c*b*strength
    return solveh_banded(a,rhs.ravel(),lower=True,check_finite=False).reshape(n,6)

x,bg = initial()
for it in range(10):
    z,dt,da = wave(x)
    moving = basis+x[:,4,None,None]*change[0]+x[:,5,None,None]*change[1]
    error = y-(moving@z[...,None])[...,0]-bg@junk.T
    jac = np.empty((n,59,6))
    for side in range(2):
        a = moving[:,:,6*side:6*side+6]
        jac[:,:,side] = (a@dt[:,side,:,None])[...,0]
        jac[:,:,side+2] = (a@da[:,side,:,None])[...,0]
    jac[:,:,4:] = (z@change.transpose(0,2,1)).transpose(1,2,0)
    cutoff = [3.5,2.8,2.25][min(it,2)]
    w = observed/(1+(error/cutoff)**2)
    if it >= 6:
        w = observed/(1+(error/3.1)**6)
    jt = jac.transpose(0,2,1)*w[:,None,:]
    bt = junk.T*w[:,None,:]
    local = bt@junk + .0001*np.eye(8)
    proj = np.linalg.solve(local,bt@jac)
    reduced = jt-proj.transpose(0,2,1)@bt
    h = reduced@jac + .0001*np.eye(6)
    rhs = (reduced@error[...,None])[...,0]
    step = fit_path(h,rhs,x,np.array([1.5e11,1.5e11,7e10,7e10,3.5e8,3.5e8]))
    x += step
    x[:,2:4] = x[:,2:4].clip(.5,1.35)
    x[:,4:] = x[:,4:].clip(-4.15,4.15)
    bg += solve(local,(bt@(error[...,None]-jac@step[...,None]))[...,0])
return wave(x)[0],x[:,4:].copy()
