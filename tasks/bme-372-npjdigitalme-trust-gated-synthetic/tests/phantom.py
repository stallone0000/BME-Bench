"""Independent forward model for paired scalp and cortical recordings."""
import numpy as np

# scalp noise, muscle, contact bursts, field error, posterior power, lateralization, flip
REGIMES = [
    (.47, 2.2, .52, .020, 1.2, .52, .20),
    (.64, 2.1, .56, .022, 1.4, .56, .24),
    (.48, 4.2, .55, .021, 1.1, .47, .30),
    (.46, 2.3, .89, .018, 1.2, .61, .18),
    (.47, 1.9, .62, .043, 1.3, .54, .26),
    (.50, 2.5, .57, .025, 2.5, .49, .20),
    (.52, 2.8, .68, .025, 1.7, .39, .35),
    (.48, 3.9, .75, .031, 1.6, .52, .33),
    (.58, 2.9, .67, .030, 2.2, .44, .27),
    (.56, 3.4, .82, .023, 1.4, .60, .40),
    (.49, 3.3, .69, .039, 2.3, .48, .23),
    (.59, 3.2, .78, .035, 1.9, .55, .31),
]
BANDS = [slice(8,14), slice(16,27)]


def sources(r, groups, strength):
    n = len(groups)
    g = max(groups)+1
    y = r.integers(2, size=n)
    sign = (2*y[:,None]-1)*np.array([1,-1])
    base = r.normal(0,.23,(g,2,2))[groups] + r.normal(0,.15,(n,2,2))
    base[:,:,1] += r.normal(0,.14,(g,1))[groups]
    base[:,1] -= .32
    # Common engagement and side-specific variability around contralateral suppression.
    drive = strength + r.normal(0,.18,(n,1)) + r.normal(0,.08,(g,1))[groups]
    lateral = -sign*drive/2 + r.normal(0,.18,(n,2)) + r.normal(0,.085,(g,2))[groups]
    change = -.18 + lateral[:,None,:]*np.array([1,.83])[None,:,None]
    change += r.normal(0,.20,(n,2,2))
    change += r.normal(0,.13,(n,1,1))
    amp = np.exp(np.stack([base, base+change],axis=1))
    z = r.normal(size=(n,2,2,2,128))
    spec = np.fft.rfft(z)
    for b,sl in enumerate(BANDS):
        f = np.arange(65)
        center = [10.5,21][b]+r.normal(0,[.65,1.4][b],(g,1,1,1))[groups]
        spec[:,:,b] *= np.exp(-.5*((f-center)/[2.3,4.3][b])**2)*((f>=sl.start)&(f<sl.stop))
    x = np.fft.irfft(spec)
    return x * (amp/x.std(-1))[...,None], y


def field(r, n):
    # Five bilateral pairs, anterior to posterior.
    xy = np.array([(x,y) for y in [-2,-1,0,1,2] for x in [-1,1]])
    centers = np.array([[-.94,0],[.94,0],[0,2],[0,-2]])
    d = xy[None,:,None,:] - centers - r.normal(0,.19,(n,1,4,2))
    f = np.exp(-np.sum(d*d,axis=-1)/2.2)
    f *= r.uniform(.85,1.15,(n,10,1))
    return f/np.linalg.norm(f,axis=1,keepdims=True)


def make(seed, regime):
    noise, muscle, bad, drift, post, strength, flip = REGIMES[regime]
    r = np.random.default_rng([seed,regime])
    train = sources(r, np.repeat(np.arange(3), 6), strength)
    while min(np.bincount(train[1],minlength=2)) < 5:
        train = sources(r, np.repeat(np.arange(3), 6), strength)
    g = 8
    group = r.permutation(np.repeat(np.arange(g),24))
    n = len(group)
    target,y = sources(r,group,strength)
    nominal = y ^ (r.random(n)<flip)
    ref = field(r,g)
    a = ref + r.normal(0,drift,ref.shape)
    t = np.arange(128)
    posterior = r.normal(size=(n,2,128))
    f = np.fft.rfft(posterior)
    f[...,:7] = f[...,15:] = 0
    eye = np.exp(-.5*((t-r.uniform(10,118,(n,2,1)))/r.uniform(2,9,(n,2,1)))**2)
    bg = np.stack([np.fft.irfft(f)*post*3, eye*r.normal(0,10,(n,2,1))],axis=2)
    scalp = a[group,None] @ np.concatenate([target.sum(2),bg],axis=2)
    # Two persistent non-cortical fields with fluctuating activation.
    m = r.normal(size=(g,10,2))
    m /= np.linalg.norm(m,axis=1,keepdims=True)
    m += ref[:,:,:2]*r.uniform(-.9,.9,(g,1,2))
    emg = r.normal(size=(n,2,2,128))*r.lognormal(0,.46,(n,2,2,1))
    scalp += muscle*(m[group,None]@emg)
    scalp += noise*r.normal(size=scalp.shape)*r.uniform(.78,1.22,(g,1,10,1))[group]
    # Local contact transients with ringing and broadband contamination.
    for i,j in np.argwhere(r.random((n,2))<bad):
        k = r.integers(10)
        env = np.exp(-.5*((t-r.uniform(10,118))/r.uniform(4,25))**2)
        wave = np.cos(2*np.pi*t*r.uniform(7,28)/128+r.uniform(-3,3))
        scalp[i,j,k] += env*(wave+.11*r.normal(size=128))*r.uniform(4,16)
    val = sources(r,np.repeat(np.arange(8),16),strength)
    test = sources(r,np.repeat(np.arange(12),16),strength)
    return (scalp,ref,group,*train), (target,y,nominal,val,test)
