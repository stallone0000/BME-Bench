import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# Each original regime has two subjects. D,H,W and pitch in mm.
REGIMES = [
    ('mr_bias', (36,44,40), (1.2,1.,1.1)),
    ('ct_breath', (40,40,48), (1.4,1.,.95)),
    ('mr_thick', (16,48,56), (2.2,.9,.8)),
    ('ct_streak', (32,44,48), (1.5,1.1,1.)),
    ('mr_focal', (40,48,44), (1.,1.,1.)),
    ('ct_noise', (36,40,52), (1.25,1.15,.9)),
]


CASES = [regime for regime in REGIMES for _ in range(2)] + [
    ('mr_drift', (40,48,52), (1.15,.9,.95)),
    ('ct_diaphragm', (44,40,48), (1.45,1.,.9)),
    ('mr_compression', (32,48,48), (1.6,.85,.95)),
    ('ct_enhanced', (40,44,52), (1.3,1.05,.95)),
]


def subject(i):
    name, shape, pitch = CASES[i]
    rng = np.random.default_rng(736831 + 977*i)
    if i % 2:
        shape, pitch = shape[::-1], pitch[::-1]
    brain = name.startswith('mr')
    size = np.array(shape)[:,None,None,None]
    grid = np.indices(shape, dtype=float)
    pad = 7
    material = np.indices(tuple(np.array(shape)+2*pad), dtype=float)-pad
    z,y,x = (material-(size-1)/2)/(.43*size)
    radius = z*z + y*y + x*x + .046*np.sin(9*x+3*y)*np.cos(8*z)
    if brain:
        radius += .16*x*x + .07*np.cos(15*y+4*z)*np.sin(13*x)
        labels = np.select([radius<.65, radius<.94, radius<1.06], [2,1,3])
        labels[(z/.22)**2+((y+.08)/.35)**2+((abs(x)-.18)/.09)**2<1]=4
        if name == 'mr_focal':
            labels[((x-.38)**2+(z+.28)**2+(y-.19)**2)<.052]=6
        tones = [0,.49,.67,.26,.15,.39,.84]
    else:
        labels = np.select([radius<.82,radius<1.06],[1,2])
        labels[((x+.32)/.55)**2+((y+.12)/.52)**2+((z+.16)/.45)**2<1]=3
        labels[((abs(x)-.46)/.21)**2+((y-.32)/.25)**2+(z/.38)**2<1]=4
        labels[(x/.16)**2+((y-.58)/.17)**2<1]=5
        tones = [0,.38,.23,.57,.68,.86,.47]
    for j in range(19):
        center = rng.uniform(-.6,.6,(3,1,1,1))
        axes = rng.uniform(.07,.23,(3,1,1,1))
        blob = ((((z,y,x)-center)/axes)**2).sum(0)<1
        labels[blob & (labels!=0)] = 4+j%3
    texture = np.zeros_like(x)
    for sigma, amplitude in ((.85,.052),(2.1,.042)):
        noise = gaussian_filter(rng.normal(size=x.shape),sigma)
        texture += amplitude*noise/noise.std()
    atlas = gaussian_filter(np.where(labels,np.take(tones,labels)+texture,.025),.54)
    # A is the material frame. Invert the forward map at B centers.
    shift = np.array([(1.2,-.85,.74),(-.83,.96,-1.17)][i%2])[:,None,None,None]
    if name=='ct_breath':
        shift *= 1.36
    angle = rng.uniform(-np.pi,np.pi,(3,1,1,1))
    def motion(p):
        r = (p-(size-1)/2)/size
        a,b,c = r
        twist = np.stack((.43*b,-1.38*c,1.38*b)) * (-1)**i
        wave = np.sin(5.7*np.roll(r,1,0)+angle)*np.cos(3.1*r)
        # Residual nonrigid motion in voxel units, evaluated in material space.
        if name == 'mr_drift':
            twist += np.stack((-1.1*c, .9*a, 1.1*a))
        elif name == 'ct_diaphragm':
            twist[0] += 1.35*np.exp(-9*((a+.25)**2+b*b+.6*c*c))
        elif name == 'mr_compression':
            twist -= 1.1*r*np.exp(-6*(b*b+c*c))
        elif name == 'ct_enhanced':
            twist[1] += .65*np.sin(6*a+3*c)
        return shift + twist + (.67 if name in ('ct_breath','mr_focal') else .48)*wave
    back = -motion(grid)
    for _ in range(26):
        back = -motion(grid+back)
    assert np.max(abs(back+motion(grid+back))) < 1.e-9
    target = np.stack((motion(grid), back))
    coords = [grid+pad, grid+back+pad]
    tissue = np.stack([map_coordinates(labels,p,order=0) for p in coords])
    scans = []
    for side,p in enumerate(coords):
        v = map_coordinates(atlas,p,order=3)
        r = grid/size
        if side:
            v = np.maximum(v,0)**(1.055 if i%2 else .95)
            v *= 1+(.095 if name=='mr_bias' else .028)*np.sin(4*r[1]+2*r[2])
            if name == 'mr_drift':
                v *= 1 + .12*np.cos(4*r[0]-3*r[2])
            elif name == 'ct_diaphragm':
                v = gaussian_filter(v, (.25,.28,.65))
            elif name == 'mr_compression':
                v = np.hypot(v + rng.normal(0,.015,shape), rng.normal(0,.015,shape))
            elif name == 'ct_enhanced':
                v += .082*gaussian_filter((tissue[side]==3).astype(float),.8)
            if name=='ct_streak':
                v += .034*np.sin(45*r[1]+13*r[2])*np.exp(-28*(r[0]-.43)**2)
        v += rng.normal(0,.022 if name=='ct_noise' else .008,shape)
        scans.append(v.clip(0,1))
    return np.asarray(scans,np.float32)[:,None], pitch, target, tissue
