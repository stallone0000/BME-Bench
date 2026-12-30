"""Private synthetic segmented receiver acquisitions."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace, binary_dilation

# H W coils peripheral shots acceleration family noise navigator noise shift
CASES = [
 (80,88,6,4,5,'random',.0025,.038,.6),
 (88,96,8,6,6,'lattice',.0032,.055,1.3),
 (96,80,8,5,7,'density',.002,.045,1.6),
 (96,96,10,7,8,'random',.003,.055,1.1),
 (88,80,6,6,5,'scatter',.004,.07,1.5),
 (96,88,8,4,6,'stripes',.002,.035,1.6),
 (80,96,8,6,7,'lattice',.0035,.06,1.3),
 (96,96,10,5,8,'scatter',.0025,.05,1.7),
 (88,88,6,5,5,'density',.0038,.065,1.1),
 (96,80,8,7,6,'random',.003,.07,1.5),
 (88,96,8,4,7,'stripes',.0025,.04,.9),
 (96,96,10,6,8,'density',.0038,.05,1.7),
]


def anatomy(rng,h,w,i):
    # Partial volume by area quadrature, warped cortical boundary, CSF,
    # white matter, deep nuclei, small foci and branching vessels.
    n = 3
    y,x = np.mgrid[:n*h,:n*w]
    x = (x+.5)*2/(n*w)-1+rng.uniform(-.045,.045)
    y = (y+.5)*2/(n*h)-1+rng.uniform(-.04,.04)
    a = rng.uniform(-.3,.3)
    x,y = x*np.cos(a)-y*np.sin(a),y*np.cos(a)+x*np.sin(a)
    x /= rng.uniform(.69,.81)
    y /= rng.uniform(.83,.91)
    r = np.hypot(x,y)
    phi = np.arctan2(y,x)
    folds = (.038*np.cos(23*phi+9*r)+.029*np.cos(37*phi-4*r+i)
             +.046*np.sin(10*phi+i*.83)) * np.minimum(1,r*1.5)
    fluid,gm,wm = [(.23,.53,.74),(.92,.66,.42),(.33,.71,.54)][i%3]
    m = np.zeros_like(x)
    m[r<1] = .7
    m[r<.955] = .09
    m[r<.914] = fluid
    m[r+.52*folds<.85] = gm
    m[r+folds<.693] = wm
    u = np.abs(x+.024*np.sin(9*y))
    m[(u<.012)&(np.abs(y)>.29)&(r<.835)] = fluid
    m[((u-.14-.055*np.sin(8*y))/.079)**2+((y+.025)/.26)**2<1] = fluid
    m[((u-.34)/.094)**2+((y+.05)/.21)**2<1] = .88*gm
    for _ in range(10):
        a = rng.uniform(-np.pi,np.pi)
        d = rng.uniform(.21,.65)
        rad = rng.uniform(.023,.074)
        b = np.hypot(x-d*np.cos(a),(y-d*np.sin(a))*rng.uniform(.65,1.7))
        m[b<rad] += rng.choice([-.16,.19])
    for j in (-1,1):
        m[(abs(x-j*(.46+.054*np.sin(12*y+i)))<.012)&(abs(y)<.35)] = .14
    m = np.clip(m,0,1)*(.95+.05*np.sin(6*x+i)*np.cos(5*y))
    phase = (.65*np.sin(2.7*x+i)+.4*np.sin(4*y-x)+rng.uniform(-1,1)
             +.35*x*y+.22*np.cos(5*x+3*y+i))
    avg = lambda v:v.reshape(h,n,w,n).mean((1,3))
    return avg(m*np.exp(1j*phase))


def fft(x):
    return np.fft.fftshift(np.fft.fft2(x,axes=(0,1),norm='ortho'),axes=(0,1))


def make(i):
    h,w,c,b,acc,mode,s,nv,shift = CASES[i]
    rng = np.random.default_rng(539721+139*i)
    x = anatomy(rng,h,w,i)
    ky,kx = np.mgrid[:h,:w]
    dy,dx = ky-h//2,kx-w//2
    u,v = dx/w*2,dy/h*2
    t = 2*np.pi*np.arange(c)/c + rng.uniform(0,1)
    xx,yy = u[...,None],v[...,None]
    cu,cv = np.cos(t),np.sin(t)
    sens = np.exp(1j*(t+1.7*(xx*cv-yy*cu)+.46*xx*yy*cu))
    sens /= (.24+(xx-1.08*cu)**2+(yy-1.08*cv)**2)**1.24
    sens *= rng.uniform(.7,1.25,c)
    sens /= np.linalg.norm(sens,axis=-1,keepdims=True)
    k = fft(x[...,None]*sens)
    acs = np.maximum(abs(dx),abs(dy))<=4
    count = round(h*w/acc)-acs.sum()
    radius = np.hypot(u,v)
    priority = rng.random((h,w))
    if mode=='density':
        priority *= .22+radius**2
    elif mode=='lattice':
        priority += ((kx+3*ky)%acc!=0)
    elif mode=='scatter':
        from scipy.ndimage import minimum_filter
        priority += priority!=minimum_filter(priority,size=3)
    elif mode=='stripes':
        priority += ((2*kx+ky)%5>1)
    priority[acs] = np.inf
    idx = np.argsort(priority.ravel())[:count]
    shot = np.full((h,w),-1,np.int16)
    shot[acs] = 0
    if i%2:
        idx = np.sort(idx)
    shot.flat[idx] = np.arange(count)%b+1
    p = rng.uniform(-1,1,(b+1,3))*[1.15,shift,shift]
    p[0] = 0
    basis = np.stack([np.ones_like(u),-np.pi*v,-np.pi*u],axis=-1)
    phase = (basis*p[shot]).sum(-1)
    noise = s*rng.uniform(.65,1.35,c)
    def z(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    y = k*np.exp(1j*phase[...,None])+noise*z(k.shape)
    y[shot<0] = 0
    bad = np.zeros(y.shape,bool)
    # Transient complex receiver interference in a subset of samples.
    for q in rng.choice(idx,size=count//(9+i%6),replace=False):
        r,d = divmod(q,w)
        f = rng.choice(c,size=1+i%3,replace=False)
        y[r,d,f] += rng.uniform(.035,.16)*z(len(f))
        bad[r,d,f] = True
    mid = np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
    nav = k[mid][None]*np.exp(1j*(p@basis[mid].reshape(-1,3).T)).reshape(b+1,5,5,1)
    nav += nv*z(nav.shape)
    scan = dict(y=y.astype('F'), sens=sens.astype('F'), shot=shot,
                nav=nav.astype('F'), noise=noise, nav_noise=nv)
    return scan,(x,k,p,bad,basis)


def metrics(scan,truth,image,params):
    x,k,p,bad,basis = truth
    shot = scan['shot']
    pred = fft(image[...,None]*scan['sens'])
    norm = np.linalg.norm
    hf = lambda x:gaussian_laplace(abs(x),.85,mode='reflect',truncate=4.)
    diff = abs(image)-abs(x)
    unseen = shot<0
    air = ~binary_dilation(abs(x)>0,iterations=2)
    err = np.einsum('hwd,sd->shw',basis,params[1:]-p[1:])
    theta = (basis*params[shot]).sum(-1)
    residual = pred*np.exp(1j*theta[...,None])-scan['y']
    inlier = (shot>=0)[...,None]&~bad
    return np.array([norm(diff)/norm(x), norm(hf(image)-hf(x))/norm(hf(x)),
                     norm((pred-k)[unseen])/norm(k[unseen]),
                     np.sqrt(np.mean(err**2)),np.sqrt(np.mean(diff[air]**2)),
                     norm(residual[inlier])/norm(k[inlier])])
