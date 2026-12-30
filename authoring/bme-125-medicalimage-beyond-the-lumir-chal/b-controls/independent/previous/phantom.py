import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates

REGIMES = ['pose', 'anisotropic', 'bias', 'noise', 'focal', 'ghost']
SHAPES = [(40,48,40),(32,48,44),(44,52,40),(40,46,42),(42,48,44),(38,50,40),
          (42,50,38),(44,56,32),(38,48,46),(44,48,42),(40,52,42),(42,46,40)]

def sample(a, p):
    return map_coordinates(a, p, order=1, mode='nearest')

def exponential(v, x):
    u = v / 128
    for _ in range(7):
        u = u + np.stack([sample(c, x+u) for c in u])
    return u

def pair(i):
    k = i % 6
    rng = np.random.default_rng(68741 + 173*i)
    shape = SHAPES[i]
    spacing = np.array([168.,192.,164.])/shape
    if i == 1:
        spacing[0] = 6.
    x = np.indices(shape, dtype=float)
    z = (x+.5)/np.array(shape)[:,None,None,None] - .5
    def field(s):
        a = blur(rng.normal(size=shape), s)
        return (a-a.mean())/a.std()

    # Stationary residual pose and correlated expansion and shear.
    v = np.zeros_like(x)
    for _ in range(22):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        phase = (axis[:,None,None,None]*z).sum(0)*rng.uniform(5,10)+rng.uniform(0,6.28)
        v += rng.normal(size=(3,1,1,1))*np.sin(phase)
    v -= v.mean(axis=(1,2,3),keepdims=True)
    v *= .63/v.std()
    v += rng.uniform(-.55,.55,(3,1,1,1))
    if k == 0:
        v[1] += 1.7*z[2]
        v[2] -= 1.7*z[1]
        v[0] += .65
    truth = [exponential(s*v,x) for s in (1,-1)]

    # Shared material coordinates with cortical folds, paired deep structures,
    # ventricular horns and a posterior inferior cerebellar compartment.
    a,b,c = z/np.array([.388,.42,.39])[:,None,None,None]
    a = a + .09*b + .035*field(3)
    b = b + .035*field(3)
    l = abs(c)
    radius = np.sqrt(a*a+b*b+c*c) + .018*field(1.3)
    fold = field(.94)
    tissue = np.where(radius+.105*fold < .76, 1, 2)
    tissue[(radius>.66)&(fold>1.32)] = 3
    tissue[(l<.034)&(a>-.1)] = 3
    tissue[((a+.02)/.13)**2+((b+.04)/.42)**2+((l-.14-.09*b)/.095)**2<1] = 4
    tissue[((a+.19)/.14)**2+((b-.06)/.19)**2+((l-.17)/.14)**2<1] = 5
    tissue[((a+.035)/.18)**2+((b+.12)/.24)**2+((l-.34)/.115)**2<1] = 6
    tissue[((a+.31)/.115)**2+((b-.20)/.26)**2+((l-.38)/.135)**2<1] = 7
    tissue[((a+.59)/.30)**2+((b-.42)/.42)**2+(c/.57)**2<1] = 8
    tissue[radius>1] = 0
    labels = np.where(tissue, tissue+8*(c>0),0)
    levels = ([0,1.65,1.09,.42,.32,1.29,1.41,1.04,1.2] if i<6 else
              [0,.91,1.36,2.,2.15,1.23,1.12,1.5,1.38])
    material = np.take(levels,tissue)*(1+.115*field(.85)+.065*field(2.1))
    images, masks = [], []
    for j,s in enumerate((.5,-.5)):
        p = x + exponential(s*v,x)
        lab = map_coordinates(labels,p,order=0,mode='constant')
        assert np.bincount(lab.ravel(),minlength=17)[1:].min()>=32
        im = map_coordinates(material,p,order=3,mode='constant')
        im = blur(im,.44+.075*j)
        im *= (1+(.105 if k==2 else .034)*field(8))*rng.uniform(.85,1.14)
        if k==4 and j:
            im += .68*np.exp(-((a-.18)**2+(b+.24)**2+(c-.38)**2)/.036)
        if k==5 and j:
            im += .105*np.roll(im,shape[1]//4,axis=1)
        im += rng.normal(0,.06 if k==3 else .017,shape)
        images.append(np.where(blur((lab>0).astype(float),.65)>.015,im,0).clip(0,4).astype('f'))
        masks.append(lab)
    return images, spacing, masks, truth
