import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

# loss, focal loss, oedema, scatter noise, blur, residual setup,
# truncation width, streak count, polymer fraction, jaw outliers
REGIMES = [
 (5,3,1,100,.90,1.0, 6,1,.78,.15),
 (2,5,2,110,1.1,1.3, 8,1,.69,.20),
 (1,2,4,100,1.0,1.4, 4,2,.76,.12),
 (3,3,2,155,1.2,1.1, 6,3,.63,.18),
 (2,4,2,115,1.0,2.2, 6,1,.70,.30),
 (4,5,1, 95,.85,1.6,14,1,.61,.15),
 (2,2,3,120,1.3,1.1, 6,2,.93,.20),
 (3,4,2,110,.85,1.6, 8,5,.77,.18),
 (1,4,4,125,1.1,1.7, 9,2,.72,.25),
 (4,4,2,135,1.2,1.6,12,3,.79,.18),
 (2,3,3,140,1.0,2.1,10,3,.86,.29),
 (3,5,3,110,1.3,1.9,13,2,.93,.25),
]


def phantom(seed, group, index):
    rng = np.random.default_rng([seed, group, index])
    u, n = rng.uniform, rng.normal
    loss, focal, edema, sd, blur, setup, width, streaks, density, bad = REGIMES[group]
    Z, A = (18, 20, 22)[(index//3)%3], (72,80,88)[(index+index//3+group)%3]
    z = np.arange(Z)[:,None]
    theta = np.arange(A)*2*np.pi/A
    co, si = np.cos(theta), np.sin(theta)
    def smooth(sz, sa):
        v = gaussian_filter(n(size=(Z,A)), (sz,sa), mode=('reflect','wrap'))
        return (v-v.mean())/v.std()
    def spot(wz, wa):
        center = u(0, 2*np.pi)
        return np.exp(-.5*((z-u(4,Z-4))/wz)**2 + (np.cos(theta-center)-1)/wa**2)

    plan = 1/np.hypot(co/u(51,69),si/u(54,73)) + 0.08*(z-Z*.46)**2
    plan += u(-4,4)*co + u(-4,4)*si + 1.35*smooth(3,4)
    mask = plan + np.clip(2.5 + .85*smooth(4,6), .6, 5.)
    plastic = np.clip(density + .18*n(size=plan.shape),.14,1.1)
    thickness = np.array(u(1.6,2.6))
    lesion = spot(u(1.6,3.5),u(.16,.40))
    swell = spot(u(2.,4.),u(.24,.50))
    target = plan - np.clip(4 + 1.45*smooth(4,7) - 3*lesion, .5, 8)
    slow = -loss*(1+.18*smooth(4,6)) - focal*lesion
    fast = edema*swell + .45*smooth(2,3)
    fx = np.array([1,3,5,8,10,12,15][:3+2*(index%3)])
    offset = np.arange(-16.,17.)
    hu, bone, sigma, truth = [], [], [], []
    peak = u(.4,.9)
    for f in fx:
        t = f/15.
        body = plan + slow*t + fast*np.exp(-((t-peak)/.32)**2) + .28*smooth(2,3)
        truth.append(body)
        dx, dy = u(-setup,setup,2)
        landmarks = n([dx,dy],.20,(24,2))
        corrupt = rng.choice(24,int(bad*24),replace=False)
        landmarks[corrupt] += n(size=2)*2.3+n(size=(len(corrupt),2))
        bone.append(landmarks)
        # Translate a piecewise linear closed contour and intersect scanner rays.
        x, y = body*co+dx, body*si+dy
        ang = np.unwrap(np.arctan2(y,x),axis=1)
        k = np.array([np.searchsorted(row,theta) for row in ang])
        i = k% A
        j = (k-1)%A
        x1,y1,x2,y2 = x[z,j],y[z,j],x[z,i],y[z,i]
        skin = (x1*y2-y1*x2)/((y2-y1)*co-(x2-x1)*si)
        shell = np.maximum(mask+.22*smooth(3,5),skin+u(.0,.22))
        psf = blur*u(.90,1.10)
        sigma.append(psf)
        r = plan[...,None]+offset
        s = psf*(1+.04*smooth(2,4))[...,None]
        polymer = np.clip(plastic+n(0,.08,plan.shape),.05,1.18)
        v = ndtr((skin[...,None]-r)/s)
        d = (shell[...,None]-r)/s
        v += polymer[...,None]*(ndtr(d+thickness/s)-ndtr(d))
        v *= (1+.035*smooth(3,6))[...,None]
        v += (.045*smooth(2,4))[...,None]
        for _ in range(streaks):
            v += (u(-.55,.55)*spot(u(1,3),u(.06,.18)))[...,None]*np.cos(offset*u(.1,.6)+u(0,6))
        v = 1000*v-1000+n(0,sd,r.shape)
        # Coherent concentric bands across scanner rows. Spatial periods
        # and phases vary across acquisitions.
        for w in u(.57,1.75,4):
            amp = u(72,164)*(1+.50*np.cos(z*u(.16,.38)+u(0,6.28)))
            v += amp[...,None]*np.cos(w*r+u(0,6.28))
        start = rng.integers(A)
        v[(((np.arange(A)-start)%A < width) & (abs(z-u(2,Z-2))<u(3,7)))] = np.nan
        v[rng.random(plan.shape)<.04] = np.nan
        hu.append(v)
    return dict(plan=plan, mask=mask, plastic=plastic, thickness=thickness,
                target=target, jaw=np.array([[0., -30., 3.*(Z-4)]]), fx=fx,
                offset=offset, bone=np.array(bone), sigma=np.array(sigma),
                hu=np.array(hu)), np.array(truth)
