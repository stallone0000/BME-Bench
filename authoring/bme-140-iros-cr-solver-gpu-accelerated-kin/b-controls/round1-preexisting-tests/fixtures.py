from apertures import case_at
SEED = 93021
import numpy as np
from physics import response,poses,swept
from scipy.spatial.transform import Rotation

families=['straight departure','proximal reversal','distal sweep','lag transition','gain shear','crossing exclusions']
families += ["rolling throat","reverse fold","long roll","pulsed lag","cross bend","rapid reversal"]
def family(i):
    return families[i//2 if i < 12 else i-6]
def unit(a):
    return np.stack((np.cos(a),np.sin(a)),-1)

def generate(i):
    if i >= 12:
        return case_at(i-12, SEED)
    rng=np.random.default_rng(SEED+137*i)
    h=i//2
    t=np.arange(33)[:,None]*np.pi/16
    phase=rng.uniform(-np.pi,np.pi,4)
    # Oscillatory modes in cumulative section bends
    prefix=(.095*(t/np.pi)[...,None]*unit(-phase)+.258*unit(t+phase)+.051*unit(-2*t+phase[::-1])+
            .014*unit(3*t+phase*2))
    delta=np.diff(prefix,axis=1,prepend=np.zeros((33,1,2)))
    base=unit(phase)*np.array([.37,.54,.45,.52])[:,None]
    if h==0: base=-delta[0]
    if h==1: base[0]=0
    if h==2: base[3]*=1.48
    u=base+delta
    if i%2: u=u[::-1].copy()
    lag=.24+(.24 if h==3 else .12)*np.sin(2*t+phase)
    g=np.broadcast_to(np.eye(2),(33,4,2,2)).copy()
    g[...,0,1]=(.09 if h==4 else .031)*np.cos(t+phase)
    g[...,1,0]=-.037*np.sin(2*t-phase)
    g[...,0,0]+=.04*np.sin(t+phase)
    bias=.012*unit(2*t-phase)
    sign=np.arange(-1,2)[:,None,None]
    c=dict(lag=np.clip(lag+.009*sign,0,.5),
           gain=g+.001*sign[...,None,None]*np.eye(2),
           bias=bias+.00165*sign[...,None]*unit(t+phase))
    # Keep the phantom within the design envelope even when the modes
    # reinforce each other. Scale about the calibrated zero-bend offset.
    drive = response(u,c) - c['bias']
    peak = max(np.linalg.norm(u,axis=-1).max(),
               np.linalg.norm(drive,axis=-1).max() + np.linalg.norm(c['bias'],axis=-1).max())
    u = u * min(1., 1.43/peak)
    c.update(start=u[0],goal=u[-1])
    T=poses(response(u,c))
    X=T[...,:3,3]
    a=t[:,0]
    noise=np.stack([np.sin(7*a),np.sin(9*a),np.sin(6*a)],1)
    c['position']=X[1,:,-1]+.49*noise
    c['rotation']=T[1,:,-1,:3,:3]@Rotation.from_rotvec(np.deg2rad(.415*noise[:,::-1])).as_matrix()
    m=6+i%5
    radii=rng.uniform(3,8,m)
    centers=[]
    for j,r in enumerate(radii):
        k=([7,10,14] if h==1 else [26,31,35] if h==2 else [10,16,21,27,32])[j%(3 if h in (1,2) else 5)]
        angle=phase[j%4]+j*np.pi+.32*np.sin(2*a+j)
        if h==5 or j==0: angle+=.54*(-1.)**np.arange(33)
        d=np.einsum('tij,tj->ti',T[1,:,k,:3,:2],unit(angle))
        lo,hi=0.,60.
        for _ in range(23):
            mid=(lo+hi)/2
            y=X[1,:,k]+mid*d
            if swept(X-y[:,None]).min()<r+3.5+.79: lo=mid
            else: hi=mid
        centers.append(X[1,:,k]+hi*d)
    c.update(centers=np.stack(centers,1),radii=radii)
    return c
