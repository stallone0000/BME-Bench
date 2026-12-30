import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace, binary_dilation

# height, width, coils, shots, peripheral coverage, noise, nav noise, spike rate
REGIMES = {
    'reference-edge': [(16,20,4,2,.82,.00065,.002,0),(32,36,6,3,.69,.001,.003,.004)],
    'interleaved-lines': [(48,56,8,5,.5,.001,.004,.005),(60,52,8,6,.5,.001,.004,.006)],
    'oblique-motion': [(56,64,8,9,.62,.001,.005,.006),(72,56,8,7,.61,.001,.005,.008)],
    'impulsive': [(60,64,8,4,.67,.001,.004,.021),(64,72,10,6,.64,.001,.004,.025)],
    'unequal-noise': [(64,60,8,6,.7,.0019,.004,.006),(72,80,10,7,.68,.0018,.005,.008)],
    'variable-density': [(80,84,10,8,.52,.001,.004,.006),(88,96,12,9,.5,.001,.004,.007)],
    'sparse-motion': [(72,76,8,8,.39,.001,.006,.009),(80,72,10,9,.37,.001,.007,.012)],
    'sparse-interference': [(80,88,10,7,.41,.0014,.005,.019),(88,84,12,8,.38,.00125,.006,.022)],
    'wide-density': [(96,104,10,8,.5,.0016,.003,.012),(104,112,12,9,.49,.00155,.003,.013)]
}
NAMES = ['magnitude','detail','unseen','calibration','air','inlier','peak']
MEAN = np.array([.00385,.0164,.0156,.0048,.000435,.0122])
MAX = np.array([.00531,.0237,.0214,.00672,.000755,.0221,1.12])


def encode(z, sens):
    return np.fft.fftshift(np.fft.fft2(z[...,None]*sens, axes=(0,1), norm='ortho'), axes=(0,1))


def create(i, family, spec):
    h,w,c,s,coverage,std,ns,rate = spec
    rng = np.random.default_rng(131590+i)
    r,t = np.indices((h,w))
    v,u = (r-h//2)/h,(t-w//2)/w
    b = np.stack((np.ones_like(v),-2*np.pi*v,-2*np.pi*u),axis=-1)
    y,x = 2*v+rng.uniform(-.06,.06),2*u+rng.uniform(-.05,.05)
    phi = np.arctan2(y,x)
    mask = (x/.69)**2+(y/.79)**2 < 1+.065*np.sin(5*phi+i)
    m = (.53+.06*y+.04*np.cos(4*x+y))*mask
    m += .21*(mask & (x*x+y*y>.38))
    for j in range(15):
        a,d = rng.uniform(-.48,.48,2)
        angle = rng.uniform(0,np.pi)
        z = ((x-a)+1j*(y-d))*np.exp(1j*angle)
        inside = (z.real/rng.uniform(.055,.25))**2+(z.imag/rng.uniform(.035,.14))**2<1
        m[inside & mask] = rng.uniform(.15,.88)
    m[(abs(x-.16*np.sin(7*y+i))<1.15/w)&(abs(y)<.45)] = .9
    obj = gaussian_filter(m,.56,truncate=2.5,mode='constant')*np.exp(
        1j*(.35*np.sin(3*x+i)+.4*y+.25*x*y+.22*np.cos(4*y-x)))
    theta = 2*np.pi*np.arange(c)/c+rng.uniform(0,.8)
    along = x[...,None]*np.cos(theta)+y[...,None]*np.sin(theta)
    across = y[...,None]*np.cos(theta)-x[...,None]*np.sin(theta)
    maps = np.exp(1.45*along+1j*(3.9*across+theta+.32*along*across))
    maps = (maps/np.linalg.norm(maps,axis=2,keepdims=True)).astype('c8')
    k = encode(obj,maps)
    p = rng.uniform(-1,1,(s,3))*[1.25,1.55,1.55]
    p[0] = 0
    if family in ('oblique-motion','sparse-motion'):
        p[1:3] = [[1.5,-2,2],[-1.5,2,-2]]
    shot = rng.integers(1,s,(h,w),dtype=np.int16)
    if family=='interleaved-lines':
        axis = r if i%2 else t
        shot[:] = 1+(axis//2)%(s-1)
        shot[axis%2==1] = -1
    else:
        if family in ('variable-density','wide-density'):
            coverage = coverage+.27-1.35*(v*v+u*u)
        shot[rng.random((h,w))>coverage] = -1
    def center(n):
        return np.s_[h//2-n:h//2+n+1,w//2-n:w//2+n+1]
    shot[center(4)] = 0
    def noise(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    scale = std*np.linspace(.55,1.45,c)
    data = k*np.exp(1j*(b*p[shot]).sum(-1))[...,None]+noise(k.shape)*scale
    data[shot<0] = 0
    spikes = (rng.random(k.shape)<rate)&(shot[...,None]>0)
    data[spikes] += rng.uniform(.055,.18,spikes.sum())*np.exp(1j*rng.uniform(-np.pi,np.pi,spikes.sum()))
    nav = k[center(2)]*np.exp(1j*np.einsum('hwj,sj->shw',b[center(2)],p))[...,None]
    nav += ns*noise(nav.shape)
    scan = dict(y=data.astype('c8'), sens=maps, shot=shot, nav=nav.astype('c8'),
                noise=scale, nav_noise=ns)
    return scan,(obj,k,p,b,spikes)


def score(scan, truth, image, params):
    x,k,p,b,spikes = truth
    z = image.astype('c16')
    l = encode(z,scan['sens'])
    shot = scan['shot']
    missing = shot==-1
    valid = (~missing[...,None]) & ~spikes
    predicted = l*np.exp(1j*(b*params[shot]).sum(-1))[...,None]
    air = ~binary_dilation(abs(x)>0,iterations=2)
    def detail(a):
        return gaussian_laplace(abs(a),.85,mode='reflect',truncate=4.)
    def rel(a,ref):
        return np.linalg.norm(a-ref)/np.linalg.norm(ref)
    def rms(a):
        return np.sqrt(np.mean(abs(a)**2))
    return np.array([rel(abs(z),abs(x)),rel(detail(z),detail(x)),rel(l[missing],k[missing]),
        np.hypot(rel(z,x),rms(b@(params[1:]-p[1:]).T)), rms((abs(z)-abs(x))[air]),
        np.linalg.norm((predicted-scan['y'])[valid])/np.linalg.norm(k[valid]), abs(z).max()])
