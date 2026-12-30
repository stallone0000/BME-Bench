"""Paired, skull-stripped digital head phantoms. All lengths in mm."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates as sample
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial.transform import Rotation

# Motion RMS scale, correlation, contraction, noise, bias, through-slice scale,
# tumor radius, recurrence offset, secondary foci, artifact.
REGIMES = [
 (2.6,20, .16,.012,.05,4.0,14,23,0,'clean'),
 (3.2,18, .20,.014,.06,4.7,17,25,1,'drift'),
 (2.6,16, .14,.022,.05,5.1,13,24,0,'noisy'),
 (2.8,20, .29,.012,.04,4.4,19,20,0,'cavity'),
 (2.8,16, .16,.014,.06,4.1,11,31,2,'multifocal'),
 (3.0,19, .17,.016,.08,4.5,15,35,1,'distant'),
 (2.8,17, .15,.014,.05,5.6,12,21,1,'thick'),
 (3.2,20, .19,.013,.09,4.0,15,25,0,'coil'),
 (2.8,18, .17,.014,.06,4.3,14,25,1,'ghost'),
 (3.0,17, .15,.012,.05,4.7, 9,20,0,'small'),
 (2.7,17, .22,.015,.06,4.2,16,28,1,'drop'),
 (3.1,18, .20,.017,.07,4.5,15,23,2,'mixed'),
]


def warp(a, u, h, order=1):
    q = np.indices(u.shape[:3]) + (u/h).transpose(3,0,1,2)
    return sample(a, q, order=order, mode='nearest')


def case(seed, r, rep):
    amp, ell, collapse, noise, bias, dz, radius, offset, nfocus, mode = REGIMES[r]
    rng = np.random.default_rng([seed,r,rep])
    shape = (36,40,32)
    h = np.array([4.,4.,dz])
    centre = h*(np.array(shape)-1)/2
    P = np.indices(shape).transpose(1,2,3,0)*h-centre
    norm = lambda a: np.sqrt((a*a).sum(axis=-1))

    def texture(mm):
        a = blur(rng.normal(size=shape),mm/h)
        return (a-a.mean()) / a.std()

    def unit():
        a = rng.normal(size=3)
        return a/np.linalg.norm(a)

    # Curved cortex, interhemispheric fissure, horns, deep GM and convoluted WM.
    x,y,z = (P + np.stack([texture(14)*2 for _ in h],-1)).transpose(3,0,1,2)
    rho = np.sqrt((x/64)**2+(y/73)**2+(z/58)**2)
    brain = (rho+.012*texture(5)<1) & (norm(P/centre)<.97)
    horns = ((abs(x)-10-5*np.cos(y/12)) / 6)**2 + ((y+3)/31)**2 + ((z-5*np.cos(y/14))/7)**2
    folds = texture(5)
    csf = (horns<1) | ((abs(x)<2.3)&(z>10)) | ((rho>.72)&(folds>1.14))
    wm = np.clip((.78-rho)*5+.43*folds+.24*texture(8),0,1)
    wm *= (horns>1.1) & ~csf
    t1 = .52 + .23*wm - .33*csf + .037*texture(3)
    t2 = .56 - .21*wm + .30*csf + .038*texture(3)
    c = np.array([rng.choice([-1,1])*23,rng.uniform(-15,15),rng.uniform(-11,11)])
    d = norm((P-c)/[1,.91,1.08]) + 1.7*texture(6)
    base = np.select([d<.58*radius,d<radius,d<radius+7],[1,3,2],0).astype('u1')*brain
    core = (base==1)|(base==3)
    pre = np.stack([t1,t2])
    pre[:,base==2] += np.array([-.06,.16])[:,None]
    pre[:,base==3] = np.array([.94,.62])[:,None]
    pre[:,base==1] = np.array([.27,.74])[:,None]
    pre = np.stack([blur(im*brain,.42) for im in pre])*brain
    pre = np.clip(pre,0,1).astype('f')

    # Smooth nonrigid residual plus an inward pre-to-post tissue shift.
    A = Rotation.from_rotvec(.042*unit()).as_matrix() + rng.normal(0,.009,(3,3))
    b = unit()*2.8
    aff = np.r_[A.ravel(), b+.82*unit()]
    local = np.stack([texture(ell) for _ in h],-1)
    window = np.exp(-.5*(norm(P/centre)/.92)**4)
    local *= window[...,None]
    local -= local[brain].mean(0)
    local *= amp/np.sqrt(np.mean(norm(local[brain])**2))
    lesion = (P-c)*np.exp(-.5*(norm(P-c)/17)**2)[...,None]
    g = (P-b)@np.linalg.inv(A).T - P + local + collapse*lesion
    # Invert the sampled reverse map at baseline voxel centres.
    f = -g
    for _ in range(12):
        f = -np.stack([warp(a,f,h) for a in g.transpose(3,0,1,2)],-1)
    moving = np.stack([warp(a,g,h,3) for a in pre])
    support = warp(brain.astype(float),g,h)>.46
    cavity = warp(core.astype(float),g,h)>.35
    # Recurrence on a displaced rim, irregular margins and satellites.
    def focus(rad, separation):
        for _ in range(100):
            direction = unit()
            point = c + direction*separation
            if norm(point/[64,73,58])<.64:
                break
        return norm((P+g-point)/[1,1.13,.93])/rad + .10*texture(5)
    dist = focus(10.,offset)
    for i in range(nfocus):
        dist = np.minimum(dist,focus(7.5,offset+3))
    follow = np.select([dist<.49,dist<1, cavity, dist<1.52],[1,3,4,2],0).astype('u1')*support
    for label, value in [(1,[.25,.74]),(3,[.91,.62]),(4,[.18,.86])]:
        moving[:,follow==label] = np.array(value)[:,None]
    moving[:,follow==2] += np.array([-.055,.12])[:,None]
    for j in range(2):
        moving[j] *= 1 + bias*np.tanh(texture(28)) + rng.uniform(-.035,.035)
        moving[j] += noise*rng.normal(size=shape)
    if mode in ('ghost','mixed'):
        moving[0] += .065*np.roll(moving[0],10,axis=1)
    if mode in ('drop','mixed'):
        moving[1,:,:,rng.integers(9,22)] *= .46
    if mode == 'drift':
        moving[1] *= 1+.06*np.sin(z/8)
    post = np.clip(moving*support,0,1).astype('f')
    distance = edt(~core,sampling=h)
    scores = np.exp(-distance/16)*(.38+.60*wm)*brain
    scores[core] = 1
    if (rep+r)%3==1:
        scores[scores<.4] = 0
    elif (rep+r)%3==2:
        scores = np.round(32*scores)/32
    inputs = dict(pre=pre,post=post,spacing=h,parameters=aff,centre=centre,
                  baseline=base,follow=follow,brain=brain,scores=scores.astype('f'))
    return inputs,f,g
