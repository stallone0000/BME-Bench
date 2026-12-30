"""Multi-echo gradient echo simulation, independent of submitted operators."""
import numpy as np
from scipy import ndimage as ndi

SEED = 131881,3347227629
REPLICAS = 6
# Grid, receive channels, shots, coverage, noise scales, interference incidence
GROUPS = {
    'stagger': (40,48,7,5,[.52,.30,.38,.46],.0011,.008,.004),
    'lines': (48,48,8,6,[.50,.33,.50,.33],.0012,.009,.003),
    'late': (48,56,8,6,[.63,.43,.34,.19],.0010,.014,.005),
    'bursts': (56,48,9,7,[.52,.38,.40,.49],.0014,.011,.017),
}

def encode(x, maps):
    k = np.fft.fft2(x[...,None]*maps, axes=(1,2), norm='ortho')
    return np.fft.fftshift(k, axes=(1,2))

def modulation(b, p, shot):
    angles = np.sum(b * p[np.arange(len(p))[:,None,None],shot],axis=-1)
    return np.exp(1j*angles)[...,None]

def acquire(group, j):
    h,w,c,s,d,sd,ns,rate = GROUPS[group]
    block,j = divmod(j,3)
    rng = np.random.default_rng(SEED[block] + 101*list(GROUPS).index(group)+j)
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
    # Subpixel species densities. Each voxel has one effective decay constant.
    fat = np.where(rho>.84, .84, .09) + .04*np.cos(5*l+3*m)
    fat[(abs(l+.13*np.sin(7*m))<.038)&(rho<.78)] = .42
    relax = 28+12*(rho>.8)+7*np.sin(4*m+2*l)
    for _ in range(11):
        lesion = abs(z-complex(*rng.uniform(-.48,.48,2)))<rng.uniform(.035,.12)
        fat[lesion] = rng.uniform(.25,.96)
        relax[lesion] = rng.uniform(32,96)
    def voxel(u):
        return u.reshape(h,4,w,4).mean((1,3))
    envelope = 1+.07*x-.05*y*y
    W,F = (voxel(mag*q)*envelope for q in (1-fat,fat))
    decay = voxel(relax)
    phi = rng.uniform(-1,1)+.6*x-.31*y+.45*x*y+.17*np.sin(3*y+j)
    drift = (.85*x-.52*y+.28*x*y+.29*np.sin(3*x+y+a))
    field = rng.choice([-1,1])*(59+6*j)*drift + rng.uniform(-9,9)
    times = np.array([0.,.75,1.5,2.])/220
    t = times[:,None,None]
    X = (W+F*np.exp(-2j*np.pi*220*t))*np.exp(1j*phi+t*(2j*np.pi*field-decay))
    theta = np.arange(c)*2*np.pi/c+rng.uniform(0,2*np.pi)
    along = x[...,None]*np.cos(theta)+y[...,None]*np.sin(theta)
    across = y[...,None]*np.cos(theta)-x[...,None]*np.sin(theta)
    maps = np.exp(1.6*along + 1j*(theta+3.8*across+1.3*along))
    maps = (maps/np.linalg.norm(maps,axis=-1,keepdims=True)).astype('complex64')
    K = encode(X,maps)
    ends = rng.uniform(-1,1,(2,s,3))*[1.45,1.95,1.95]
    ends[:,0] = 0
    if group=='late':
        ends[:,-1] = [[1.5,-2,2],[-1.5,2,-2]]
    P = ends[0]+(t/t[-1])*(ends[1]-ends[0])
    shot = rng.integers(1,s,(4,h,w),dtype=np.int16)
    for e in range(4):
        mask = rng.random((h,w))<d[e]
        if group=='lines':
            axis = (r,k,k,r)[e]
            mask = ((axis+j+e)%(2+e%2)==0)
        elif group=='stagger':
            shot[e] = (r+2*k+e)%(s-1)+1
        elif group=='late':
            prob = np.clip(d[e]+.37-.97*np.hypot(u,v),.09,.95)
            mask = rng.random((h,w))<prob
        shot[e,~mask] = -1
    def center(rad):
        return np.s_[:,h//2-rad:h//2+rad+1,w//2-rad:w//2+rad+1]
    shot[center(4)] = 0
    sd_c = sd*rng.permutation(np.linspace(.74,1.26,c))[None,:]*np.array([1,1,1.05,1.12])[:,None]
    Y = K*modulation(b,P,shot)+noise(K.shape)*sd_c[:,None,None,:]
    Y[shot<0] = 0
    spikes = rng.random(K.shape)<rate
    if group=='bursts':
        spikes |= np.roll(spikes,1,2)
    spikes &= shot[...,None]>0
    Y[spikes] += .084*noise(spikes.sum())
    nav = K[center(2)][:,None]*np.exp(1j*np.einsum('hwk,esk->eshw',b[center(2)[1:]],P))[...,None]
    scan = dict(y=Y.astype('complex64'),sens=maps,shot=shot,noise=sd_c,times=times,
                nav=(nav+ns*noise(nav.shape)).astype('complex64'),nav_noise=np.full(4,ns))
    return scan,(X,K,P,b,spikes)

def errors(scan, truth, Z, p):
    X,K,P,b,spikes = truth
    L = encode(Z,scan['sens'])
    shot = scan['shot']
    U = shot==-1
    I = (shot[...,None]>=0)&~spikes
    Yhat = L*modulation(b,p,shot)
    def detail(a):
        return np.stack([ndi.gaussian_laplace(abs(v),.85,mode='reflect',truncate=4.) for v in a])
    norm = np.linalg.norm
    roi = abs(X[0])>=.2
    def loss(a):
        return np.log(np.maximum(abs(a[0,roi]),1e-6)/np.maximum(abs(a[-1,roi]),1e-6))
    R2 = np.mean(np.einsum('hwk,esk->eshw',b,(p-P)[:,1:])**2)
    return [norm(detail(Z)-detail(X))/norm(detail(X)),
            norm((L-K)[U])/norm(K[U]), np.sqrt(np.mean((loss(Z)-loss(X))**2)),
            np.hypot(norm(Z-X)/norm(X),np.sqrt(R2/2)), norm((Yhat-scan['y'])[I])/norm(K[I])]
