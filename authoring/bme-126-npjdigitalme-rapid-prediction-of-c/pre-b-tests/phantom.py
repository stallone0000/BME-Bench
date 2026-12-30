"""Deterministic layered ventricular phantoms and independent travel-time reference."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from integral_transform import project

# Radius, depth, ellipticity, twist, wall, basal circumference sample count,
# contrast, footprint, contact count, timing bias SD, pick SD, dropout, false polarity.
REGIMES = [
    (26, 77, .86, .34, 10, 30, .57, 2.4, 164, 4.6, .48, .10, .75),
    (31, 84, .76,-.44,  8, 35, .82, 2.9, 174, 5.5, .54, .12, .23),
    (22, 65, .93, .55, 13, 28, .49, 2.0, 138, 5.0, .40, .16, .82),
    (33, 81, .82, .14,  7, 37, .90, 2.4, 176, 6.0, .60, .08, .32),
    (25, 88, .75,-.50, 10, 33, .71, 3.0, 162, 4.8, .46, .14, .70),
    (29, 72, .91, .29, 12, 34, .74, 2.5, 153, 6.3, .41, .11, .16),
    (27, 69, .78,-.24, 11, 30, .85, 2.9, 140, 5.9, .52, .13, .63),
    (35, 89, .94, .44,  9, 38, .88, 2.4, 190, 4.7, .55, .15, .73),
    (24, 74, .96,-.56, 12, 31, .65, 2.1, 158, 6.1, .60, .09, .22),
    (30, 75, .84, .36,  8, 36, .63, 2.2, 148, 5.4, .48, .16, .82),
    (32, 85, .79,-.37, 10, 35, .89, 3.1, 166, 5.7, .52, .13, .18),
    (28, 80, .90, .51, 11, 34, .79, 2.7, 160, 6.2, .56, .14, .67),
]


def shell(rng, radius, depth, ell, twist, thick, count):
    rows = []
    nr = round(depth / 5)
    for layer in (0, .5, 1):
        for k in range(nr + 1):
            u = np.pi/2 * k/nr
            n = max(1, round(count*np.sin(u)))
            a = (np.arange(n) + rng.random())*2*np.pi/n + twist*np.cos(u)
            h = thick*layer
            x = (radius+h)*np.sin(u)*np.cos(a)
            y = (ell*radius+h)*np.sin(u)*np.sin(a)
            z = -(depth+h)*np.cos(u)*np.ones(n)
            rows.extend(zip(x+twist*z*z/depth/3, y, z, a, np.full(n,u), np.full(n,layer)))
    rng.shuffle(rows)
    x,y,z,a,u,l = np.array(rows).T
    xyz = np.c_[x,y,z] + rng.normal(0,.24,(len(x),3))
    helix = np.deg2rad((1-l)*rng.uniform(42,79) - l*rng.uniform(42,79))
    circ = np.c_[-np.sin(a),np.cos(a),0*a]
    long = np.c_[np.cos(a)*np.cos(u),np.sin(a)*np.cos(u),np.sin(u)]
    fiber = circ*np.cos(helix[:,None]) + long*np.sin(helix[:,None])
    # Overlapping perfusion territories with a curved boundary.
    az = a + rng.uniform(-np.pi,np.pi) + .6*np.sin(3*u)
    score = 4*np.cos(az[:,None] - np.arange(6)*np.pi/3)
    score += 2.3*np.cos(np.arange(6)*np.pi)*(u[:,None]-.9)
    score += rng.normal(0,.28,score.shape)
    fraction = np.exp(1.65*score)
    fraction /= fraction.sum(1,keepdims=True)
    # Neighbors limited to adjacent layers and local chords in the wall.
    tree = cKDTree(xyz)
    _, j = tree.query(xyz, k=21)
    pairs = np.sort(np.c_[np.repeat(np.arange(len(x)),20),j[:,1:].ravel()],axis=1)
    i,j = np.unique(pairs,axis=0).T
    ok = (np.abs(l[i]-l[j]) < .8) & (np.abs(u[i]-u[j]) < .32)
    return xyz, np.c_[i[ok],j[ok]], fiber, fraction, l, a, u


def transit(c):
    i,j = c['edges'].T
    delta = c['xyz'][j]-c['xyz'][i]
    eye = np.eye(3)
    def endpoint(k):
        metric = eye - .8*c['moment'][k]
        length = np.sqrt((delta * (metric @ delta[:,:,None]).squeeze(-1)).sum(1))
        return length[:,None]*c['fractions'][k]/1.5
    return endpoint(i)+endpoint(j)


def propagation(c, coef, d, ids):
    i,j = c['edges'].T
    n = len(c['xyz'])
    graph = csr_matrix(((coef / np.sqrt(d)).sum(axis=1),(i,j)),shape=(n,n))
    return 6. + dijkstra(graph, directed=False, indices=ids)


def simulate(c, coef, d, focus):
    t = propagation(c,coef,d,np.r_[focus,c['leads']])
    t[1:] = np.minimum(t[0], t[1:] + c['delay'][:,None])
    return t


def make(index, replicate):
    rng = np.random.default_rng([1849302,index,replicate])
    cfg = REGIMES[index]
    contrast, width, m, bias, noise, missing, polarity = cfg[6:]
    xyz, edges, fiber, frac, layer, az, u = shell(rng,*cfg[:6])
    cloud = xyz + rng.normal(0,.7,xyz.shape)
    nbr = cKDTree(xyz).sparse_distance_matrix(cKDTree(cloud), 3*width, output_type='coo_matrix')
    args = [torch.from_numpy(v) for v in (xyz,cloud,fiber,frac,np.array([nbr.row,nbr.col], dtype=np.int64))]
    moment, fractions = project(*args, width)
    endo = np.flatnonzero(layer==0)
    epi = np.flatnonzero(layer==1)
    origin = rng.uniform(-np.pi,np.pi)
    foci = endo[(np.cos(az[endo]-origin)>.1)&(u[endo]>.44)]
    focus = rng.choice(foci)
    avail = epi[(np.cos(az[epi]-origin)<.4)&(u[epi]>.28)]
    leads = rng.choice(avail, size=36, replace=False)
    probes = [rng.choice(endo)]
    probes.append(rng.choice(endo[np.linalg.norm(xyz[endo]-xyz[probes[0]],axis=1)>42]))
    d = np.exp(rng.uniform(-.68,-.3)+rng.permutation(np.linspace(-contrast,contrast,6))+rng.uniform(-.11,.11,6))
    contacts = rng.choice(endo,size=m,replace=False)
    c = dict(xyz=xyz,edges=edges,moment=moment,fractions=fractions,
             foci=foci,leads=leads,delay=rng.uniform(0,12,len(leads)),
             probes=np.array(probes),contacts=contacts)
    coef = transit(c)
    times = propagation(c,coef,d,[focus,*probes])[:,contacts].T
    # Spatially correlated contact registration error shared across beats.
    dist = np.linalg.norm(xyz[contacts,None]-xyz[contacts],axis=2)
    field = np.exp(-.5*(dist/9.)**2) @ rng.normal(size=m)
    b = bias*(.84*field/field.std()+.54*rng.normal(size=m))
    real = times + b[:,None] + rng.normal(0,noise,times.shape)
    def nuisance():
        sign = np.where(rng.random(times.shape)<polarity,1,-1)
        return times + b[:,None] + sign*rng.uniform(4,27,times.shape)
    blank = rng.random(times.shape)<missing
    picks = np.stack([np.where(blank,nuisance(),real),
                      nuisance(),nuisance()],axis=-1)
    c['picks'] = np.sort(picks,axis=-1)
    labels = np.full(real.shape,-1,dtype=np.int64)
    labels[~blank] = (picks < real[:,:,None]).sum(2)[~blank]
    return c, (focus,d,coef,simulate(c,coef,d,focus),labels)
