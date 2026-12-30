import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates

# anatomical scales, torsion, regional deficit, slice shift, phase hole,
# surface hole, signal noise, shortest period, timing dispersion
REGIMES = {
    'short-wide': (1.09,.87,.08,.55,.32,12,12,.09,8,.04),
    'elongated': (.92,1.11,-.10,.62,.35,12,13,.10,8,.05),
    'twist': (1,1,.145,.50,.40,14,11,.10,8,.04),
    'countertwist': (1,.98,-.14,.52,.37,12,12,.11,8,.05),
    'hypokinetic': (1,1,.08,1.22,.28,11,10,.09,9,.04),
    'dyssynchronous': (1,.96,.08,.75,.31,11,12,.09,8,.13),
    'misregistration': (1.03,1,.09,.58,.87,12,12,.10,8,.05),
    'phase-void': (1,1,.10,.54,.35,22,10,.09,8,.04),
    'missing-contour': (.95,1,.09,.55,.32,10,24,.10,8,.04),
    'weak-signal': (1,.96,-.09,.5,.33,10,11,.19,9,.04),
    'aliasing': (1.04,1,.09,.55,.34,10,12,.08,6,.04),
    'combined': (1.05,.93,-.11,.8,.52,16,16,.13,7,.08),
}


def generate(i, mesh):
    ed, labels, low, high, edges, _ = mesh
    width,length,twist,loss,shift,hole,gap,noise,p,delay = list(REGIMES.values())[i]
    rng = np.random.default_rng(730019 + 103*i)
    x = ed * [width, 2-width, length]
    x[:, 0] += rng.uniform(-.06,.06)*x[:, 2]
    n = len(x)-len(edges)
    a,b,c = x[high].transpose(1,0,2)
    normal = np.zeros_like(x)
    for j in high.T:
        np.add.at(normal,j,np.cross(b-a,c-a))
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    center,late,void,blind = x[rng.choice(n,4,replace=False)]
    # Separate mid-wall sectors for delayed shortening and transient shear.
    def sector(anchor, opposite=None):
        valid = (np.abs(x[:n,2])<27) & (np.linalg.norm(x[:n,:2],axis=1)>23)
        if opposite is not None:
            valid &= np.linalg.norm(x[:n]-opposite,axis=1)>40
        candidates = x[:n][valid]
        return candidates[np.argmin(np.linalg.norm(candidates-anchor,axis=1))]
    center = sector(center)
    late = sector(late, center)
    radial = center / np.linalg.norm(center)
    shear = np.array([-late[1],late[0],0]) / np.linalg.norm(late[:2])
    drift = rng.uniform(-2,2,3)
    drift[2] += 3
    t = np.arange(1,8)[:,None,None]/7
    s = .5-.5*np.cos(np.pi*t)
    def motion(y):
        u,v,z = y.T
        def bump(at):
            return np.exp(-np.sum((y-at)**2,axis=1)/(2*13**2))[:,None]
        bulk = y * [-.145,-.155,-.106] + drift
        tangent = np.stack([-v,u,z*0],axis=1)
        bulk += twist*z[:,None]/53*tangent
        shortening = s + delay*np.sin(np.pi*t)*u[:,None]/50
        deficit = (s - .35*np.sin(np.pi*t)) * (2.5+loss)*bump(center)*radial
        sliding = 2.8*np.sin(1.5*np.pi*t)*bump(late)*shear
        return shortening*bulk + deficit + sliding
    truth = motion(x)
    basis = Rotation.random(random_state=rng).as_matrix()
    period = p + np.array([0.,1.2,2.5])
    # Sample a complex anisotropic volume, including background and slice errors.
    pitch = np.array([3.3,3.3,6.5])
    origin = x.min(0)-pitch
    idx = (x[:n]-origin)/pitch
    shape = tuple(np.ceil(idx.max(0)).astype(int)+2)
    grid = np.indices(shape).reshape(3,-1).T
    y = origin + pitch*grid
    bias = rng.normal(size=3)
    bias *= .36/np.linalg.norm(bias)
    biased = motion(y)+s*(bias+y@rng.normal(0,.002,(3,3)))
    biased += rng.normal(0,.042,(7,shape[2],3))[:,grid[:,2]]
    vol = np.exp(2j*np.pi*(biased@basis.T)/period)
    signal = np.empty((7,n,3),complex)
    for k,j in np.ndindex(7,3):
        signal[k,:,j] = map_coordinates(vol[k,:,j].reshape(shape),idx.T,order=1)
    q = rng.uniform(.48,.99,signal.shape)*abs(signal)
    signal += noise*(rng.normal(size=q.shape)+1j*rng.normal(size=q.shape))
    bad = rng.random(q.shape)<.024
    signal[bad] = np.exp(2j*np.pi*rng.random(bad.sum()))
    q[bad] *= .42
    q[:,np.linalg.norm(x[:n]-void,axis=1)<hole] = 0
    q[rng.random(q.shape)<.04] = 0
    phase = np.angle(signal)/(2*np.pi)
    phase[q==0] = 0
    slab = np.floor(x[:,2]/8).astype(int)
    ids,inv = np.unique(slab,return_inverse=True)
    offset = rng.normal(0,shift,(7,len(ids),2))
    offset -= offset.mean(axis=1,keepdims=True)
    w = rng.uniform(.35,1,(7,len(x)))
    dist = (truth*normal).sum(2)+(offset[:,inv]*normal[:,:2]).sum(2)
    dist += rng.normal(0,.047,w.shape)/np.sqrt(w)
    bad = rng.random(w.shape)<.023
    dist[bad] += rng.normal(0,1.6,bad.sum())
    w[:,np.linalg.norm(x-blind,axis=1)<gap] = 0
    w[rng.random(w.shape)<.12] = 0
    dist[w==0] = 0
    return dict(xyz=x,phase=phase,quality=np.minimum(q,1.),basis=basis,
                period=period,normal=normal,distance=dist,weight=w,slab=slab),truth
