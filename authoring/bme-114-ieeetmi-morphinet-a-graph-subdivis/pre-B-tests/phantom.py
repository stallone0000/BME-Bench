"""Private manufactured cine acquisitions on the ventricular surface."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from model.geometry import LocalMeshWarper, rest_mesh

# radial shortening, longitudinal shortening, torsion, focal excursion,
# delayed side, azimuth, tag pitch, slice count, phase noise, dropout, strip motion
CASES = [
    (.21,.15, .23, 3.2, .13,  .3, 11.,15,.43,.09,.42),
    (.28,.11,-.14, 3.4,-.14, 1.5, 10.,13,.46,.13,.58),
    (.13,.19, .25,-3.8, .17,-1.9,  9.,17,.51,.15,.36),
    (.18,.12,-.32, 3.7,-.11, 2.4, 12.,11,.42,.11,.52),
    (.25,.15, .13,-4.1, .18,-.6, 10.,15,.48,.17,.50),
    (.10,.08, .17, 4.4,-.21,  .8,  8.,13,.51,.21,.69),
    (.26,.18, .21, 3.0, .11,-2.7, 11.,12,.55,.12,.46),
    (.19,.11,-.26,-3.9, .16, 1.7, 10.,17,.58,.19,.60),
    (.23,.12, .13, 4.5,-.19, -.7,  9.,14,.49,.24,.55),
    (.15,.16,-.19, 3.3, .21, 2.8,  9.,11,.54,.18,.46),
    (.22,.14, .27,-3.6,-.16,-1.2, 11.,13,.61,.15,.56),
    (.19,.17,-.15, 4.3, .17, .45, 10.,12,.46,.27,.66),
]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def normals(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    area = np.cross(b-a, c-a)
    out = np.zeros_like(x)
    for i in f.T:
        np.add.at(out, i, area)
    return unit(out)


def case(k):
    rng = np.random.default_rng(190731 + k * 227)
    rand = rng.standard_normal
    s, l, torsion, excursion, lag, angle, pitch, nz, sigma, drop, shift = CASES[k]
    ed, labels, low, high, edges, _ = rest_mesh()
    ed = ed * rng.uniform(.9, 1.10, 3)
    ed[:, 0] *= 1 + .12 * np.sin(angle) * np.tanh(ed[:, 0]/18)
    n = len(ed) - len(edges)
    normal = normals(ed, high)
    basis = Rotation.random(random_state=rng).as_matrix()
    period = pitch * rng.uniform(.89, 1.16, 3)
    t = np.arange(1, 8) / 7.
    q = (1 - np.cos(np.pi*t)) / 2
    regional = unit(np.array([np.cos(angle), np.sin(angle), rng.uniform(-.8,.8)]))
    focus = 33*regional
    recoil = unit(rand(3))
    bulk = rand(3) * 1.35
    width = rng.uniform(12., 19.)
    axis = unit(rand(3))
    centre = ed[rng.integers(n)]
    patch = ed[rng.choice(n,4,replace=False)]
    dirs = unit(rand((4,3)))
    offsets = rng.uniform(-.22,.22,4)

    def motion(p):
        x, y, z = p.T
        side = np.tanh((x + .27*y)/19)
        delay = lag * side
        tau = t[:,None] - delay * np.sin(t[:,None]*np.pi)
        a = .5 - .5*np.cos(np.pi*tau)
        phi = torsion * (z/50 - .15)*a + .042*np.sin(2*np.pi*t[:,None])
        compress = 1 - s*a*(1 + .16*side + .1*z/45)
        X = (np.cos(phi)*x - np.sin(phi)*y)*compress - x
        Y = (np.sin(phi)*x + np.cos(phi)*y)*compress - y
        Z = -l*a*(z+20) + 1.2*side*np.sin(np.pi*t[:,None])
        u = np.stack((X,Y,Z), axis=2) + q[:,None,None]*bulk
        bell = np.exp(-np.sum((p-focus)**2,axis=1)/(2*width**2))
        u += (excursion * bell * a)[...,None]*regional
        bell = np.exp(-np.sum((p-centre)**2,axis=1)/500)
        u += (2.6 * np.sin(1.4*np.pi*t[:,None]) * bell)[...,None]*recoil
        for loc, dr, late in zip(patch, dirs, offsets):
            envelope = np.exp(-np.sum((p-loc)**2,axis=1)/340.)
            rise = .5-.5*np.cos(np.pi*(t-late*np.sin(np.pi*t)))
            u += 3.2*envelope[None,:,None]*rise[:,None,None]*dr
        return u

    truth = motion(ed)
    # Synthetic anisotropic displacement encoding. Sample complex data,
    # including the signal voids, before computing phase at material sites.
    shape = (nz, 31, 31)
    grid = np.stack(np.meshgrid(*[np.linspace(-64,64,m) for m in shape],
                                indexing='ij'), -1).reshape(-1,3)[:,::-1]
    u = motion(grid)
    drift = .65*rand(3) + grid @ rand((3,3))*.012
    u += q[:,None,None]*drift
    u += rng.normal(0, .24, (7,nz,1,3)).repeat(31*31,2).reshape(u.shape)
    u += rand(u.shape)*sigma
    signal = np.exp(2j*np.pi*((u @ basis.T) / period))
    dropout = (rng.random((7,len(grid),1)) < drop) | (grid @ axis > 37-k%4*3)[None,:,None]
    dropout |= (np.abs(grid[:,2]-rng.uniform(-35,35,(7,1))) < (k%3+1)*3)[...,None]
    ghost = rng.random(u.shape) < .035 + drop/6
    signal[ghost] = np.exp(2j*np.pi*rng.random(ghost.sum()))
    signal *= ~dropout
    sampler = LocalMeshWarper()
    coords = torch.as_tensor(np.broadcast_to(ed[:n]/64.,(7,n,3)).copy())
    def sample(buf):
        vol = buf.reshape(7,*shape,3)[...,::-1].transpose(0,4,1,2,3).copy()
        return sampler.sample_gradient_field(torch.tensor(vol),coords).numpy()
    observed = sample(signal.real) + 1j*sample(signal.imag)
    # Independent signed-distance observations on registered SAX strips.
    slab = np.floor((ed[:,2]+rng.uniform(0,8))/rng.uniform(6,10)).astype(int)
    _, group = np.unique(slab, return_inverse=True)
    move = shift * rand((7,group.max()+1,2))
    offset = (move[:,group]*normal[:,:2]).sum(-1)
    d = (truth*normal).sum(-1) + offset
    w = np.broadcast_to(np.where(labels < 4, 1., 0.),d.shape).copy()
    w[:,(ed[:,2] > 39-k%4*4) | (ed[:,2] < -43+k%3*4)] = 0
    w[rng.random(d.shape) < .32 + drop] = 0
    w[:,labels == 3] *= .65
    d += rand(d.shape)*.25/np.maximum(.5,w)
    spike = rng.random(d.shape) < .07
    d[spike] += rand(spike.sum())*2.8
    data = dict(xyz=ed, phase=np.angle(observed)/(2*np.pi),
                quality=np.abs(observed).clip(0,1), basis=basis, period=period,
                normal=normal, distance=np.where(w>0,d,0), weight=w, slab=slab)
    return data, truth
