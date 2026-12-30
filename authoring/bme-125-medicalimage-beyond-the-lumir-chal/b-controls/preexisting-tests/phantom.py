"""Private paired acquisitions. Coordinates here follow the native array axes."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from numpy import exp, sin, cos, sqrt, abs

# contrast, shape, bias, noise, slice blur, ghost, expansion, focal change, motion
CASES = [
    ('T1', (40,48,36), .18,.022,.51,.00, .00,.00,1.00),
    ('T2', (42,50,38), .29,.030,.61,.00, .10,.00,1.10),
    ('IR', (44,48,36), .23,.026,.74,.06,-.05,.45, .96),
    ('T1', (40,52,34), .34,.035,1.05,.00, .19,.25, .92),
    ('T2s',(44,50,38), .24,.023,.50,.09, .00,.00,1.16),
    ('T2', (40,48,34), .17,.041,1.12,.05,-.14,.00,1.03),
    ('T1', (44,52,40), .27,.017,.43,.00, .21,.00,1.21),
    ('IR', (42,50,36), .30,.028,.66,.07, .16,.55,1.13),
    ('T2s',(42,48,36), .35,.031,.93,.04,-.08,.20, .95),
    ('T1', (40,50,38), .21,.026,.67,.10,-.20,.40,1.18),
    ('T2', (44,52,38), .32,.019,.53,.00, .22,.35,1.09),
    ('IR', (44,52,40), .24,.036,.83,.00, .00,.60,1.22),
]
TISSUE = {
    # air, cortex, white, sulcus, ventricle, deep gray, hippocampus, cerebellum, stem
    'T1':  [0,.72,1.,.18,.16,.81,.68,.76,.92],
    'T2':  [0,.73,.49,1.,1.04,.61,.76,.70,.56],
    'IR':  [0,.87,.63,.18,.11,.74,.89,.75,.68],
    'T2s': [0,.77,.60,.94,1.,.47,.70,.69,.62],
}

def sample(data, p, order=1):
    return map_coordinates(data, p, order=order, mode='nearest')

def exponential(v, grid):
    u = v / 512
    for _ in range(9):
        u = u + np.stack([sample(c, grid+u) for c in u])
    return u

def pair(index):
    kind, shape, bias, noise, blur, ghost, enlarge, lesion, motion = CASES[index]
    rng = np.random.default_rng(70391 + 1069*index)
    spacing = np.array([185., 229., 176.]) / shape
    grid = np.indices(shape, dtype=float)
    centered = grid - (np.array(shape)[:,None,None,None]-1)*.5
    q = centered * (2. / np.array(shape))[:,None,None,None]
    x,y,z = q

    def band(s):
        a = gaussian_filter(rng.normal(size=shape), s)
        return (a-a.mean()) / a.std()

    # Residual pose, remodeling at two length scales, and ventricular dilation.
    w = rng.normal(size=3)
    w *= 1.05/np.linalg.norm(w)
    turn = np.cross(w, q, axisa=0, axisb=0, axisc=0)
    shift = rng.normal(size=3)
    shift *= 1.9/np.linalg.norm(shift)
    v = shift[:,None,None,None] + turn
    for j in range(3):
        v[j] += 1.11*band(6.1) + .22*band(2.65)
    v *= motion
    radial = centered.copy()
    radial[2] -= 1
    v += enlarge * radial * exp(-((x/.37)**2+(y/.57)**2+((z-.07)/.38)**2))
    v *= (4.25/spacing)[:,None,None,None]
    # Attenuate motion smoothly near the edge of the field of view.
    v *= np.prod(1-.12*q**6,axis=0)
    forward, backward = exponential(v,grid), exponential(-v,grid)
    anatomy = [band(1.4),band(2.8),band(.7),band(1.1)]
    phase = rng.uniform(-np.pi,np.pi,4)
    width = rng.uniform(.078,.128) + max(enlarge,0)*.14

    def acquire(u, second):
        p = grid+u
        x,y,z = 1.065*(q + u*(2./np.array(shape))[:,None,None,None])
        fold, form, grain, medulla = [sample(a,p,3) for a in anatomy]
        x = x + .024*sin(y*6+phase[0]) + .013*form
        z = z - .085*y + .015*sin(x*9+phase[1])
        a = abs(x)
        side = (x>0).astype(np.int16)
        r = sqrt(((a-.16)/.66)**2 + ((y-.02)/.86)**2 + ((z-.075)/.735)**2)
        r += .026*form + .018*fold
        fissure = (a < .023+.024*np.maximum(z,0)) & ((z>.18)|(abs(y)>.43))
        brain = (r < 1) & ~fissure
        sulci = sin(21*y+5*x+2*fold+phase[2])+sin(17*x-13*z+phase[3]+form)
        depth = r + .08*fold + .055*sulci + .022*grain
        tissue = np.where(brain, np.where(depth<.73,2,1), 0)
        tissue[brain & (depth>.93) & (sulci>.61)] = 3
        # Paired nuclei, curved temporal structures and ventricular horns.
        def blob(cx,cy,cz,sx,sy,sz):
            return ((a-cx)/sx)**2 + ((y-cy)/sy)**2 + ((z-cz)/sz)**2 < 1
        tissue[brain & blob(.24+.11*y,.04,.01,.116,.27,.15)] = 5
        tissue[brain & blob(.32-.14*y,.12,-.19+.18*y,.093,.29,.087)] = 6
        horns = blob(.115+.60*y*y,-.01,.115-.54*y*y,width,.43,.092)
        tissue[brain & (horns | blob(.18,.25,.045,.12,.12,.123))] = 4
        tissue[blob(.225,.47,-.44,.31,.30,.26)] = 7
        tissue[blob(.015,.19-.25*z,-.46,.126,.145,.32)] = 8
        labels = 2*tissue-1+side
        labels[tissue==0] = 0
        props = np.array(TISSUE[kind]) * (1+rng.normal(0,.019,9))
        image = props[tissue] * (1 + .062*grain + .067*medulla + .028*form)
        image += (tissue==7)*.088*sin(z*58+7*y+medulla)
        if second and lesion:
            image += lesion * exp(-((x-.40)**2+(y+.18)**2+(z-.21)**2)/.015)
        # Receive sensitivity, partial volume, phase ghost, magnitude noise.
        coil = band(9)
        image *= exp(.61*bias*np.tanh(coil) + .30*bias*q[1])
        image = gaussian_filter(image, (.46,.46,blur if second else .49))
        if second:
            image += ghost*np.roll(image,shape[1]//2,axis=1)
        image = np.hypot(image+rng.normal(0,noise,shape),rng.normal(0,noise,shape))
        image[tissue==0] = 0
        image *= rng.uniform(.67,1.31)
        return image.astype('f'), labels

    fixed, lf = acquire(0*backward,False)
    moving, lm = acquire(backward,True)
    return (fixed,moving,tuple(spacing.tolist())), (lf,lm,forward,backward)
