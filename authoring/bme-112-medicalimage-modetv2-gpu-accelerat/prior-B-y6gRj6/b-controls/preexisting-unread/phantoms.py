"""Analytic tissue compartments sampled about a common material frame."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates as sample

# anatomy, pitch, displacement, twist, focal strain, shading, noise, artefact
CASES = [
 ('brain', (1.,1.,1.), 2.4, .6, .7, .09, .015, 'bias'),
 ('brain', (1.6,1.,.9), 3.1, .9, .5, .05, .024, 'thick'),
 ('brain', (1.,1.2,1.), 1.8, .3, 1.4, .12, .017, 'focal'),
 ('brain', (1.2,.95,1.), 5.4, 1.25, .8, .08, .02, 'ghost'),
 ('brain', (1.1,1.,1.3), 2.2, .5, 1.3, .14, .031, 'drift'),
 ('brain', (1.,1.,1.), 6.2, .85, 1., .07, .02, 'void'),
 ('abdomen', (2.,1.4,1.4), 6.6, .35, 1.25, .04, .018, 'breath'),
 ('abdomen', (1.4,1.5,1.2), 2.2, 1.25, .9, .07, .023, 'streak'),
 ('abdomen', (1.8,1.1,1.1), 2.6, .8, 1.4, .04, .016, 'thick'),
 ('abdomen', (1.5,1.2,1.3), 6.1, .75, .85, .04, .025, 'contrast'),
 ('abdomen', (1.6,1.4,1.5), 2.8, .55, 1.1, .05, .029, 'drift'),
 ('abdomen', (1.4,1.2,1.1), 2.1, 1.2, 1.35, .03, .016, 'vessels')
]


def exp_maps(grid, v):
    u = v / 64
    for _ in range(5):
        g = grid + u
        u = u + np.stack([sample(c, g, order=1, mode='nearest') for c in u])
    g = grid + u
    return g, u + np.stack([sample(c, g, order=1, mode='nearest') for c in u])


def generate(i):
    kind, spacing, shift, spin, strain, bias, sd, defect = CASES[i]
    rng = np.random.default_rng(721092 + 317*i)
    shape = [(40,48,48), (36,44,52), (40,44,48)][i % 3]
    grid = np.indices(shape, dtype=np.float32)
    coords = (grid + .5)*2 / np.array(shape, dtype=np.float32)[:,None,None,None] - 1
    z,y,x = coords

    def texture(s):
        t = blur(rng.standard_normal(shape, dtype=np.float32), s)
        return t / t.std()

    def ell(c,r):
        return sum(((a-b)/d)**2 for a,b,d in zip(coords,c,r))

    jitter = texture(1.45)
    lab = np.zeros(shape, np.int16)
    if kind == 'brain':
        radius = ell((0,0,0),(.83,.87,.78))
        lab[radius < 1] = 1
        lab[radius+.095*jitter < .86] = 2
        lab[radius+.095*jitter < .58] = 3
        lab[(abs(x)<.028) & (y<.55) & (z>.02)] = 0
        for s in [-1,1]:
            vent = ((z+.02-.18*y)**2/.014 + (y/.41)**2 +
                    ((x-s*(.112+.49*y*y))/.074)**2)
            lab[vent < 1] = 4
            lab[ell((-.08,.02,s*.28),(.16,.27,.09))<1] = 5
            lab[ell((-.49,.34,s*.18),(.23,.27,.245))+.1*jitter<1] = 6
        values = [0,.19,.54,.79,.12,.61,.46]
        if defect in ('focal','drift'):
            lab[ell((.18,-.16,.32),(.17,.12,.155))<1] = 4
    else:
        radius = ell((0,0,0),(1.04,.82,.92))
        lab[radius < 1] = 1
        lab[radius+.055*jitter < .8] = 2
        for n,c,r in [(3,(.17,-.1,-.31),(.47,.46,.43)),
                      (4,(.12,.08,.48),(.33,.38,.195)),
                      (5,(-.2,.275,-.33),(.295,.18,.14)),
                      (6,(-.17,.29,.295),(.28,.16,.15))]:
            lab[ell(c,r)+.07*jitter < 1] = n
        lab[(y-.475-.06*z*z)**2+x*x<.014] = 7
        lab[(x-.064*np.sin(6*z))**2+(y-.19)**2 < .0036] = 8
        for j in range(5):
            line = (y+.15+.14*np.sin(5*x+j))**2 + (z-.13*j+.17+.3*x)**2
            lab[(lab==3)&(line<.0018)] = 8
        values = [0,.24,.405,.6,.54,.7,.7,.96,.85]
    image = np.array(values, np.float32)[lab]
    image += (lab>0)*(.043*texture(.84) + .034*texture(2.2))
    image = blur(image,.53)

    direction = rng.normal(size=3)
    if defect == 'breath':
        direction = np.array([1.,.1,.05])
    v = (shift*direction/np.linalg.norm(direction))[:,None,None,None]
    axis = rng.normal(size=3)
    twist = np.cross(axis/np.linalg.norm(axis), coords, axisa=0, axisb=0, axisc=0)
    v = v + spin * 3.4 * twist * np.exp(-.65*radius)
    v += strain*np.stack([.74*texture(6.2) for _ in range(3)])
    c = rng.uniform(-.28,.28,3)
    v += strain * (coords-c[:,None,None,None])*9*np.exp(-ell(c,(.39,.41,.37)))
    if defect in ('breath','vessels','thick'):
        v[0] += 1.3*np.tanh((x+.15)*5)*np.exp(-radius)
    v = v.astype(np.float32)

    pair, truth, masks, surfaces = [], [], [], []
    for s in [1,-1]:
        g, u = exp_maps(grid, s*v)
        labels = sample(lab,g,order=0,mode='nearest')
        raw = sample(image,g,order=3,mode='nearest')
        raw *= (1 + bias*(.65*s*x + .65*texture(9)))
        raw = np.maximum(raw,0)**(1+.065*s)
        if s < 0:
            if defect == 'thick':
                raw = blur(raw,(.76,.18,.18))
            if defect == 'ghost':
                raw = .91*raw + .09*np.roll(raw,9,axis=1)
            if defect == 'void':
                raw[ell((.22,.19,-.31),(.16,.2,.23))<1] *= .53
            if defect == 'contrast':
                raw[labels==3] *= .85
            if defect == 'vessels':
                raw[labels==8] *= .64
            if defect == 'streak':
                raw += .05*np.sin(56*(x+.7*y))*np.exp(-12*(x+.7*y)**2)
            if defect == 'drift':
                raw *= 1 + .06*np.sin(21*z)
        raw += sd*rng.standard_normal(shape,dtype=np.float32)
        if kind=='brain':
            raw = np.hypot(raw,sd*rng.standard_normal(shape,dtype=np.float32))
        interior = ((grid+u >= 1) & (grid+u <= np.array(shape)[:,None,None,None]-2)).all(0)
        mask = (labels>0)&interior
        edge = np.zeros(shape,bool)
        for j in range(3):
            for a in [-1,1]:
                other = np.roll(labels,a,j)
                edge |= (other>0)&(other!=labels)&(grid[j]-a>=0)&(grid[j]-a<shape[j])
        pair.append(raw.clip(0,1))
        truth.append(u)
        masks.append(mask)
        surfaces.append(edge & mask)
    return (np.stack(pair)[:,None].astype('f'),spacing,np.stack(truth),
            np.stack(masks),np.stack(surfaces))
