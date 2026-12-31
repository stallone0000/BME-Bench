"""Follow-up MR crops. Intensities are relative to a calibrated tissue reference."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur

# bits, receiver noise, log gain, PSF, phase ghosts, cavity size, rim fraction
PROTOCOLS = [
    (1,.033,.16,.79,.04,.25,.31),
    (2,.022,.12,.63,.03,.41,.36),
    (4,.037,.13,.73,.06,.35,.28),
    (8,.031,.12,.72,.05,.42,.40),
    (3,.042,.18,.83,.08,.33,.29),
    (5,.043,.20,.93,.07,.47,.31),
    (9,.049,.14,.76,.09,.25,.33),
    (6,.035,.16,.85,.05,.44,.41),
    (10,.027,.18,.68,.09,.36,.27),
    (12,.048,.14,.90,.04,.51,.28),
    (7,.040,.16,.66,.10,.34,.24),
    (11,.049,.19,.81,.06,.52,.27),
    (13,.040,.16,.79,.09,.40,.35),
    (14,.031,.18,.74,.07,.50,.31),
    (15,.046,.20,.86,.08,.48,.25),
]
N = 28
GRID = np.indices((N,)*3) - (N-1)/2
LIB = np.array([[0,0,0,0],[-.15,-.20,.10,.29],[-.09,-.09,.32,.24],
                [.39,-.04,.20,.10],[-.31,-.32,-.24,.42]])


def make(seed, i, j):
    rng = np.random.default_rng([seed,i,j])
    bits, sig, drift, psf, ghost, hole, rim = PROTOCOLS[i]
    present = (bits & (1 << np.arange(4))) > 0
    normal = rng.standard_normal
    shape = GRID.shape[1:]

    def texture(s):
        x = blur(normal(shape), s)
        return (x-x.mean())/x.std()

    # Heterogeneous parenchyma and folded grey/white interfaces.
    t = np.tanh(1.6*texture(2.4))
    atlas = (np.array([.57,.58,.43,.40])[:,None,None,None]
             + np.array([.068,.080,-.05,-.07])[:,None,None,None]*t
             + .011*texture(.9))
    center = rng.uniform(-2.3,2.3,(3,1,1,1))
    R = np.linalg.qr(normal((3,3)))[0]
    xyz = np.einsum('ij,j...->i...',R,GRID-center)

    def radius(q, a):
        return np.linalg.norm(q / np.asarray(a)[:,None,None,None],axis=0)

    shape_scale = rng.uniform(.94,1.07)
    r = radius(xyz,[9.6,8.3,7.7])/shape_scale + .072*texture(2.2)
    dist = radius(xyz-rng.uniform(-1,1,(3,1,1,1)),[6.3,5.7,5.2])/shape_scale
    dist += .054*texture(1.8)
    lab = np.where(r < 1, 2, 0)
    lab[dist < 1] = 3
    lab[dist < 1-rim+.094*texture(1.9)] = 1
    cavity = radius(xyz-rng.uniform(-1.45,1.45,(3,1,1,1)),[6,5,4.8])
    lab[cavity+.04*texture(1.4) < hole] = 4
    # Patchy non-enhancing extension into rim.
    lab[(lab==3) & (texture(2.4)>1.14)] = 1
    signature = LIB*rng.uniform(.88,1.12,(5,4))
    noise = sig*rng.uniform(.82,1.17,4)
    target, scans = [], []
    for m in range(4):
        change = signature[lab,m] * (1+.045*texture(2.3))
        signal = atlas[m]+blur(change,psf,mode='reflect',truncate=4)
        target.append(signal)
        z,y,x = GRID/(N/2)
        field = np.einsum('i,i...->...',normal(8),[z,y,x,z*y,z*x,y*x,x*x-y*y,z*z-x*x])
        field = drift*(.3*normal()+.46*field/field.std()+.10*texture(5))
        raw = signal*np.exp(field.clip(-.42,.42))
        scale = ghost*(.5+.5*np.sin(y*4+normal()))
        raw += scale*(np.roll(raw,N//2,axis=1)-raw)
        sd = noise[m]*(1+.32*np.sin(4*x+normal()))
        scans.append(np.hypot(raw+sd*normal(shape),sd*normal(shape)))
    scans = np.array(scans)
    scans[~present] = 0.
    inputs = dict(scan=scans.astype('f'),atlas=atlas.astype('f'),signature=signature.astype('f'),
                  present=present,noise=noise.astype('f'),psf=np.array(psf))
    return inputs,lab,np.stack(target)
