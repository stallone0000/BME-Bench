"""Independent cine generator. Units are mm and cycles."""
import numpy as np
from scipy.spatial.transform import Rotation
from model.geometry import LocalMeshWarper
import torch

# component noise, slice SD, phase void, surface gap, timing, twist, focal, shear
REGIMES = {
    'oblique':     (.10,.35,11,12,.06,.09,2.2,1.6),
    'late-loss':   (.12,.45,16,12,-.08,.10,3.8,1.8),
    'reversal':    (.11,.50,13,13,.09,-.08,2.5,3.2),
    'slice-drift': (.12,.90,14,14,-.06,.10,2.6,1.7),
    'phase-void':  (.10,.40,25,11,.07,-.09,2.4,1.9),
    'surface-gap': (.09,.35,11,23,-.08,.08,2.3,1.6),
    'low-snr':     (.20,.40,12,11,.06,.08,2.2,1.5),
    'torsion':     (.12,.55,14,13,-.08,-.15,2.6,1.8),
    'dyssynchrony':(.10,.45,15,12,.14,.08,2.7,2.0),
    'short-wrap':  (.13,.55,16,14,-.09,.11,2.3,1.8),
    'long-wrap':   (.10,.60,13,12,.07,-.09,2.5,1.7),
    'mixed':       (.15,.72,18,16,-.11,.12,3.0,2.2),
}
norm = np.linalg.norm


def generate(index, template, faces):
    noise, drift, void, gap, delay, twist, loss, shear = list(REGIMES.values())[index]
    rng = np.random.default_rng(1140800 + index)
    x = template * rng.uniform(.94, 1.06, 3)
    a,b,c = x[faces].transpose(1,0,2)
    normals = np.zeros_like(x)
    np.add.at(normals, faces, np.cross(b-a,c-a)[:,None])
    normals /= norm(normals, axis=1, keepdims=True)
    slab = np.floor(x[:,2]/8).astype(int)
    ids, inv = np.unique(slab, return_inverse=True)
    q = np.arange(1,8)[:,None,None]/7
    s = (1-np.cos(np.pi*q))/2
    rates = rng.uniform(.105,.155,3)
    move = rng.uniform([-1.9,-1.9,1.2],[1.9,1.9,4.8])
    sites = x[(abs(x[:,2])<24)&(norm(x[:,:2],axis=1)>26)]
    def pick(z):
        return z[rng.integers(len(z))]
    p = pick(sites)
    r = pick(sites[norm(sites-p,axis=1)>52])
    radial = p * [1,1,0]
    tangent = np.array([-r[1],r[0],0])
    def motion(y):
        turn = np.column_stack((-y[:,1],y[:,0],np.zeros(len(y))))
        bulk = -rates*y + twist*turn*y[:,2:]/53
        local = s + delay*np.sin(np.pi*q)*y[:,0:1]/50
        def bump(center):
            return np.exp(-.5*(norm(y-center,axis=1,keepdims=True)/13)**2)
        return (s*move + local*bulk + loss*s**2*bump(p)*radial/norm(radial)
                + shear*(2*s*s-s)*bump(r)*tangent/norm(tangent))
    truth = motion(x)
    low = x[:1558]
    pitch = np.array([3.3,3.3,6.5])
    origin = low.min(0)-pitch*rng.uniform(.5,1.5,3)
    size = np.ceil((low.max(0)-origin)/pitch).astype(int)+2
    grid = np.indices(tuple(size[::-1])).reshape(3,-1)[::-1].T
    y = origin+grid*pitch
    basis = Rotation.random(random_state=rng).as_matrix()
    period = rng.uniform(6.5,11,3)
    if index == 9:
        period = np.array([6.,6.3,6.7])
    if index == 10:
        period = np.array([11.,11.6,12.])
    bias = rng.normal(size=3)
    u = motion(y)+s*(.36*bias/norm(bias)+y@rng.normal(0,.002,(3,3)))
    u += rng.normal(0,.042,(7,size[2],3))[:,grid[:,2]]
    angle = (u@basis.T)*(2*np.pi/period)
    channels = np.concatenate([np.cos(angle),np.sin(angle)],axis=2)
    channels += rng.normal(0,noise,channels.shape)
    field = channels.transpose(0,2,1).reshape(7,6,*size[::-1])
    coords = 2*(low-origin)/pitch/(size-1)-1
    # Backend returns the first three channels in reverse order.
    def sample(values):
        return LocalMeshWarper().sample_gradient_field(
            torch.tensor(values),torch.tensor(coords).expand(7,-1,-1)
        ).numpy()[:,:,::-1]
    signal = sample(field[:,:3])+1j*sample(field[:,3:])
    phase = np.angle(signal)/(2*np.pi)
    quality = np.minimum(1.,abs(signal))
    bad = rng.random(phase.shape)<.024
    phase[bad] = rng.uniform(-.5,.5,bad.sum())
    quality[bad] *= .25
    quality[rng.random(phase.shape)<.04] = 0
    quality[:,norm(low-pick(low),axis=1)<void] = 0
    h = rng.normal(0,drift,(7,len(ids),2))
    h -= h.mean(axis=1,keepdims=True)
    weight = rng.uniform(.35,1,(7,len(x)))
    distance = (truth*normals).sum(-1)+(h[:,inv]*normals[:,:2]).sum(-1)
    distance += rng.normal(size=weight.shape)*.047/np.sqrt(weight)
    distance += (rng.random(weight.shape)<.023)*rng.normal(0,1.6,weight.shape)
    weight[rng.random(weight.shape)<.12] = 0
    weight[:,norm(x-pick(x),axis=1)<gap] = 0
    distance[weight==0] = 0.
    return dict(xyz=x,phase=phase,quality=quality,basis=basis,period=period,
                normal=normals,distance=distance,weight=weight,slab=slab), truth
