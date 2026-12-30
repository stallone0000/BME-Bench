"""Segmented phase-encode planes of a compressed receive array."""
import numpy as np
from scipy.ndimage import gaussian_filter

# grid, coils, central width, segments, nominal R, noise, map drift,
# phase curvature, tracker error, sampling bias, wall thickness, tissue
PROFILES = (
    (72,6,16, 6,5.5,.006,.10,.8,.30, 0,1.45,0),
    (80,6,18, 8,6.5,.005,.20,.8,.32, 1,1.65,1),
    (80,8,16, 8,7.6,.006,.12,1.,.38,-1,1.55,2),
    (72,6,16, 7,6.0,.009,.18,1.,.46, 0,1.35,2),
    (80,8,18, 9,8.0,.005,.16,1.4,.31, 1,1.60,0),
    (80,6,16,10,6.8,.007,.22,.9,.48,-1,1.40,1),
    (72,8,16, 7,7.6,.005,.12,1.3,.40, 0,1.55,1),
    (80,6,18, 8,5.8,.010,.14,1.,.37, 1,1.25,2),
    (80,8,16, 9,9.0,.005,.14,1.,.35,-1,1.45,0),
    (72,6,16, 6,6.7,.006,.23,1.3,.42, 0,1.30,0),
    (80,8,18,10,7.0,.008,.20,1.2,.45, 1,1.35,2),
    (80,8,16, 8,8.5,.006,.17,1.1,.40,-1,1.55,1),
)


def anatomy(n, w, mode, rng):
    m = n*3
    y, x = (np.indices((m,m))-(m-1)/2)/3
    x += rng.uniform(-1.6,1.6)
    y += rng.uniform(-1.6,1.6)
    a = rng.uniform(-.23,.23)
    x, y = np.cos(a)*x-np.sin(a)*y, np.cos(a)*y+np.sin(a)*x
    u, v = x/(.405*n), y/(.472*n)
    r, theta = np.hypot(u,v), np.arctan2(v,u)
    warp = sum(rng.uniform(.008,.025)*np.sin(k*theta+rng.uniform(-3,3))
               for k in (3,5,8,13))
    r = r + r*warp
    tissue = np.select([r<.83, r<.89, r<.925, r<1],
                       [.43,.25,.08,.58], default=0.)
    cortex = .67 + .05*np.cos(7*theta+5*r)+.05*np.sin(13*theta-8*r)
    tissue[(r<cortex)] = [.35,.55,.29][mode]
    for side in [-1,1]:
        for j in range(6):
            cx, cy = side*rng.uniform(.05,.47), rng.uniform(-.52,.5)
            q = ((u-cx)/rng.uniform(.06,.21))**2+((v-cy)/rng.uniform(.045,.17))**2
            tissue[q<1] *= rng.uniform(.52,1.4)
        ventricular = ((u-side*(.13+.055*np.cos(13*v)))/.075)**2+((v+.18)/.24)**2
        tissue[ventricular<1] = [.15,.12,.65][mode]
    roi = np.zeros_like(tissue, bool)
    for cx, cy in [(-.36,.16),(.36,.16),(-.55,-.29),(.55,-.29),(.01,.52),(.02,-.52)]:
        dx = x-cx*.405*n+rng.uniform(-1.1,1.1)
        dy = y-cy*.472*n+rng.uniform(-1.1,1.1)
        radius = rng.uniform(3.1,4.4)
        angle = np.arctan2(dy,dx)
        outer = np.hypot(dx,dy*rng.uniform(.8,1.2)) - radius
        plaque = np.maximum(0,np.cos(angle-rng.uniform(-3,3)))**4
        tissue[outer<0] = (rng.uniform(.74,.95)+.09*plaque)[outer<0]
        tissue[outer<-w-.8*plaque] = rng.uniform(.025,.09)
        roi |= outer < 1.1
    def reduce(z):
        return z.reshape(n,3,n,3).mean((1,3))
    mag = gaussian_filter(reduce(tissue), .38)
    mag *= 1+.08*np.sin(3*reduce(v)+a)+.07*np.cos(4*reduce(u))
    mag *= 1+.025*gaussian_filter(rng.normal(size=(n,n)),.67)
    return mag, reduce(roi) >= .5


def unit(s):
    return s / np.linalg.norm(s, axis=0)


def make(group, replicate, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed,group,replicate]))
    n,c,a,j,R,noise,d,b,err,skew,w,mode = PROFILES[group]
    mag, roi = anatomy(n,w,mode,rng)
    y, x = (np.indices((n,n))-n//2)/n
    ang = np.arange(c)*2*np.pi/c+rng.uniform(0,2*np.pi)
    cy, cx = np.sin(ang)[:,None,None], np.cos(ang)[:,None,None]
    reach = (.6-cx*x-cy*y)**2 + (cy*x-cx*y)**2
    nom = unit(np.exp(1j*(4*(cy*x-cx*y)+ang[:,None,None])) / (.19+reach))
    def bias(size):
        coeff = rng.normal(size=(6,size,1,1))
        return sum(z*p for z,p in zip(coeff,[1,x,y,x*y,x*x,y*y]))
    maps = unit(nom*np.exp(d*(.5*bias(c)+1j*bias(c))))
    phase = b*(bias(1)+.31*np.sin(5*x+2*y+ang[0])+.25*np.sin(5*y-2*x))
    truth = maps*mag*np.exp(1j*phase)
    clean = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(truth,axes=(1,2)),
                                         norm='ortho'),axes=(1,2))
    acs = np.zeros((n,n),bool)
    acs[(n-a)//2:(n+a)//2,(n-a)//2:(n+a)//2] = True
    labels = np.where(acs,0,-1)
    weight = np.exp(-5*((1+.43*skew)*x*x+(1-.43*skew)*y*y))
    weight[acs | (x*x+y*y > .31)] = 0
    count = round(n*n/R) - a*a
    ind = rng.choice(n*n,count,replace=False,p=weight.ravel()/weight.sum())
    labels.flat[ind] = 1+np.arange(count)%j
    poses = rng.uniform(-1,1,(j+1,3))*[1.6,1.6,1.25]
    monitor = poses + rng.normal(size=poses.shape).clip(-2.3,2.3)*err*[1,1,.8]
    poses[0] = monitor[0] = 0
    dy, dx, off = poses[labels].transpose(2,0,1)
    signal = clean*np.exp(1j*(off-2*np.pi*(dy*y+dx*x)))
    z = rng.standard_normal((2,c,n,n))
    data = (signal + noise*(z[0]+1j*z[1]))*(labels>=0)
    return dict(data=data, labels=labels, nominal=nom, nacs=a, monitor=monitor, noise=noise), (truth, clean, mag, roi, poses)
