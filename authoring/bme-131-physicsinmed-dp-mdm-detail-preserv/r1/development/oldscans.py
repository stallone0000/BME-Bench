"""Independent segmented acquisitions. All unknowns stay in the parent."""
import numpy as np
from scipy import ndimage as ndi

# height, width, coils, shots, peripheral density, component SD, nav SD, spike rate
GROUPS = {
 'compact': (32, 36, 6, 2, .82, .00055, .004, .001),
 'oblique': (58, 46, 8, 5, .71, .00070, .009, .003),
 'periodic': (64, 72, 10, 6, 2/3, .00063, .008, .002),
 'impulses': (60, 56, 9, 4, .78, .00068, .007, .009),
 'navigator': (72, 68, 8, 9, .79, .00060, .016, .002),
 'variable': (80, 84, 12, 7, .66, .00078, .009, .003),
}

def encode(x, maps):
    return np.fft.fftshift(np.fft.fft2(x[...,None]*maps, axes=(0,1),
                                         norm='ortho'), axes=(0,1))

def acquire(group, j):
    h,w,c,s,d,sd,ns,rate = GROUPS[group]
    rng = np.random.default_rng(921713 + 101*list(GROUPS).index(group)+j)
    def noise(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    r,k = np.mgrid[:h,:w]
    v,u = (r-h//2)/h,(k-w//2)/w
    b = np.stack((np.ones_like(v), -2*np.pi*v, -2*np.pi*u), -1)
    # Subpixel volume fractions, paired cavities and thin curved boundaries.
    y,x = 2*v,2*u
    yy,xx = np.mgrid[:4*h,:4*w]
    a,t = rng.uniform(-.35,.35),rng.uniform(-.06,.06,2)
    z = ((xx+0.5)/(2*w)-1-t[0]+1j*((yy+.5)/(2*h)-1-t[1]))*np.exp(1j*a)
    l,m = z.real,z.imag
    rho = np.hypot(l/.69,m/.82)+.025*np.sin(11*l+2*m)
    mag = np.select([rho<.84,rho<.91,rho<.97,rho<1],[.48,.62,.18,.39])
    mag[np.hypot((abs(l)-.13+.05*np.sin(10*m))/.078,m/.24)<1]=.12
    mag[(rho<.79)&(np.sin(9*l+4*m)+np.cos(12*m)>1.13)]=.56
    for i in range(8):
        pos = rng.uniform(-.38,.38,2)
        mag[np.abs(z-complex(*pos))<rng.uniform(.023,.088)] = rng.uniform(.21,.81)
    mag[(abs(m-.09*np.sin(l*11)-.34)<.018)&(rho<.79)] = .78
    mag = mag.reshape(h,4,w,4).mean((1,3))*(1+.07*x-.05*y*y)
    phase = rng.uniform(-1,1)+.6*x-.31*y+.45*x*y+.17*np.sin(3*y+j)
    X = mag*np.exp(1j*phase)
    theta = np.arange(c)*2*np.pi/c+rng.uniform(0,2*np.pi)
    along = x[...,None]*np.cos(theta)+y[...,None]*np.sin(theta)
    across = y[...,None]*np.cos(theta)-x[...,None]*np.sin(theta)
    maps = np.exp(1.6*along + 1j*(theta+3.8*across+1.3*along))
    maps = (maps/np.linalg.norm(maps,axis=-1,keepdims=True)).astype('complex64')
    K = encode(X,maps)
    P = rng.uniform(-1,1,(s,3))*[1.5,2,2]
    P[0] = 0
    if group=='navigator':
        P[-1] = [1.5,-2,2]
    prob = d
    if group=='variable':
        prob = np.clip(d+.47-1.2*np.hypot(u,v),.42,.98)
    mask = rng.random((h,w))<prob
    if group=='periodic':
        mask = ((r,k,r+k)[j]%3)!=j
    shot = rng.integers(1,s,(h,w),dtype=np.int16)
    if group=='oblique':
        shot = ((r+2*k)%(s-1)+1).astype(np.int16)
    shot[~mask]=-1
    def center(rad):
        return np.s_[h//2-rad:h//2+rad+1,w//2-rad:w//2+rad+1]
    shot[center(4)] = 0
    sd_c = sd*rng.uniform(.76,1.24,c)
    Y = K*np.exp(1j*(b*P[shot]).sum(-1))[...,None]+noise(K.shape)*sd_c
    Y[shot<0]=0
    spikes = (rng.random(K.shape)<rate)&(shot[...,None]>0)
    Y[spikes] += .085*noise(spikes.sum())
    nav = np.stack([K[center(2)]*np.exp(1j*(b[center(2)]@p))[...,None] for p in P])
    scan = dict(y=Y.astype('complex64'), sens=maps, shot=shot, noise=sd_c,
                nav=(nav+ns*noise(nav.shape)).astype('complex64'),nav_noise=ns)
    return scan,(X,K,P,b,spikes)

def errors(scan, truth, Z, p):
    X,K,P,b,spikes = truth
    L = encode(Z, scan['sens'])
    shot = scan['shot']
    U = shot==-1
    I = (shot[...,None]>=0)&~spikes
    A = ~ndi.binary_dilation(abs(X)>0,iterations=2)
    Yhat = L*np.exp(1j*(b*p[shot]).sum(-1))[...,None]
    def detail(a):
        return ndi.gaussian_laplace(abs(a),.85,mode='reflect',truncate=4.)
    norm = np.linalg.norm
    R2 = np.mean((b@(p-P)[1:].T)**2)
    return [norm(abs(Z)-abs(X))/norm(X), norm(detail(Z)-detail(X))/norm(detail(X)),
            norm((L-K)[U])/norm(K[U]), np.sqrt((norm(Z-X)/norm(X))**2+R2),
            np.sqrt(np.mean((abs(Z[A])-abs(X[A]))**2)),
            norm((Yhat-scan['y'])[I])/norm(K[I]), abs(Z).max()]
