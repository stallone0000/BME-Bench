import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

# Scale, motion family, phase excursion, receiver spread, noise, loop.
PROFILES = [
    (.68,0,.20,1.0,.0030,0), (.92,1,.35,.91,.0032,1),
    (1.12,2,.46,.84,.0034,0), (.86,3,.52,1.2,.0037,1),
    (1.08,4,.31,.93,.0035,1), (.81,5,.64,1.0,.0039,0),
    (1.16,1,.53,1.1,.0037,0), (.95,2,.39,.78,.0032,1),
    (.87,3,.29,.86,.0039,0), (1.14,4,.60,1.2,.0036,0),
    (1.,5,.41,.89,.0038,1), (1.20,0,.61,1.1,.0040,1)
]


def grid(shape):
    return np.indices(shape).reshape(3, -1).T - (np.array(shape)-1)/2


def project(images, state, maps, mask, condition):
    shape = maps.shape[1:]
    g = grid(shape)
    out = np.zeros((*maps.shape, len(state)), complex)
    for i, p in enumerate(state):
        q = (g-p[3:6]) @ Rotation.from_rotvec(p[:3]).as_matrix()
        v = map_coordinates(images[condition[i]], (q+(np.array(shape)-1)/2).T,
                            order=1, mode='grid-constant')
        v = v * np.exp(1j*(p[6]+g@p[7:]))
        b = maps*v.reshape(shape)
        axes = (1,2,3)
        k = np.fft.fftn(np.fft.ifftshift(b, axes=axes), axes=axes, norm='ortho')
        out[..., i] = np.fft.fftshift(k, axes=axes)*mask[..., i]
    return out


def anatomy(r, xyz, j):
    x,y,z = xyz / r.uniform(.94,1.03,(3,1,1,1))
    detail = gaussian_filter(r.normal(size=x.shape), .82)
    rad = np.sqrt((x/.77)**2+((y+.03)/.87)**2+(z/.74)**2)
    border = rad + .085*detail
    tissue = np.clip((1.075-border)*7,0,1)
    gyri = np.sin(13*y+3*np.sin(5*x)+6*z) + 3*detail
    cortex = np.clip(5*(border-.62)+.46*gyri,0,1)
    vent = np.exp(-((abs(x)-.14)/.08)**2-((y-.06)/.33)**4-((z-.05)/.23)**2)
    base = tissue*(.74+.18*cortex+.13*detail-.43*vent)*(1+.09*x-.06*z)
    lesion = np.exp(-((x-r.choice([-1,1])*.38)**2+(y-r.uniform(-.3,.3))**2
                      +(z-r.uniform(-.2,.2))**2)/r.uniform(.04,.14))
    perf = tissue*(.005+.016*cortex)*(1-.85*vent)*(1+(.85 if j%3==0 else -.78)*lesion)
    perf *= 1+.14*np.sin(5*x+4*z)+.22*gaussian_filter(r.normal(size=x.shape),1.)
    return np.stack([base,base+perf])


def generate(seed, j):
    r = np.random.default_rng([seed,j])
    scale,family,drift,spread,sigma,outer = PROFILES[j]
    shape = (16+4*(j%3==1),16,12)
    xyz = (grid(shape)*2/shape).T.reshape(3,*shape)
    images = anatomy(r, xyz, j)
    coils = []
    for i in range(8):
        a = 2*np.pi*i/8 + .13*j
        pos = np.array([np.cos(a),np.sin(a),(.15+.04*(j%3))*(-1)**i])*1.12
        dist2 = ((xyz-pos[:,None,None,None])**2).sum(0)
        phase = np.einsum('i,ixyz->xyz',r.normal(size=3)*[.35,.30,.09],xyz)
        coils.append(np.exp(-spread*dist2*.54+1j*(phase+.61*np.sqrt(dist2))))
    maps = np.array(coils)
    maps /= np.sqrt((abs(maps)**2).sum(0))
    ry,rz,dz = (1,4,2) if j%2 else (2,2,1)
    _,y,z = np.indices(shape)
    labels = y%ry + ry*((z-y//ry*dz)%rz)
    order = r.permutation(4)
    codes = np.tile(order,2) if outer else order.repeat(2)
    condition = np.arange(8)//4 if outer else np.arange(8)%2
    mask = labels[...,None]==codes
    t = np.arange(8)[:,None]
    waves = [t/7, (t>=4)*1., np.sin(t*1.1), (-1.)**t*.58,
             np.exp(-.5*(t-4)**2), np.sin(t*.57)]
    move = waves[family]*r.choice([-1,1],(1,6))*r.uniform(.35,.93,(1,6))
    move += r.normal(size=(8,6))*(.13 if family!=5 else .34)
    state = np.zeros((8,10))
    state[:,:6] = np.clip(move,-1.25,1.25)*scale*np.array([.074]*3+[.96]*3)
    state[:,6:] = drift*np.tanh(r.normal(size=(8,4))+.12*t)*[1,.064,.064,.08]
    state[0] = 0
    clean = project(images,state,maps,mask,condition)
    noisy = clean + sigma*mask*(r.normal(size=clean.shape)+1j*r.normal(size=clean.shape))
    return (maps,mask,condition,sigma,noisy), (images,state,clean)
