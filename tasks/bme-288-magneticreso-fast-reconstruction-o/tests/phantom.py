"""Synthetic GRE head sections and tracked multichannel readouts."""
import numpy as np
from scipy.ndimage import gaussian_filter
from engine import geometry
import torch

# tilt, excursion, receive phase, field, local susceptibility, TE, outlier, noise, ordering
profiles = [
 (3,.023,2, 9, 5, .022,.09,.008,0),
 (7,.057,4,12, 7, .017,.06,.010,1),
 (4,.033,3,11,10, .027,.12,.006,2),
 (6,.044,5,15,12, .023,.07,.009,3),
 (2,.012,2,17, 8, .025,.14,.007,2),
 (8,.063,6,10, 7, .014,.12,.012,0),
 (5,.052,4,16,13, .021,.12,.008,1),
 (3,.021,3,13, 7, .031,.08,.010,3),
 (6,.048,3,10, 9, .024,.16,.011,2),
 (7,.034,6,14,10, .019,.09,.007,1),
 (4,.049,5,12,12, .025,.11,.012,0),
 (5,.028,4,14, 6, .028,.15,.008,3),
]


def generate(seed, profile):
    tilt, move, wind, hz, bump, te, bad, sigma, mode = profiles[profile]
    rng = np.random.default_rng(seed)
    U, Z = rng.uniform, rng.normal
    def noise(shape):
        return (Z(size=shape)+1j*Z(size=shape))/np.sqrt(2)
    n,c = 32,8
    f = np.arange(n)-n//2
    y,x = np.meshgrid(f/n,f/n,indexing='ij')
    xy = np.stack((x,y),-1)
    # variable skull, cortex, internal tissue compartments and focal inclusions
    dx,dy = U(-.022,.022,2)
    xx,yy = (x-dx)/U(.338,.382),(y-dy)/U(.396,.43)
    phi = np.arctan2(yy,xx)
    rad = np.hypot(xx,yy) + .014*np.cos(5*phi+U(-3,3))
    tissue = (rad < .91)*.73 + (rad < .77+.035*np.sin(10*phi))*(-.23)
    tissue += .52*((rad>.965)&(rad<1.046))
    for sign in [-1,1]:
        tissue[np.hypot((xx-sign*.16+yy*.10*sign)/.10,(yy-.03)/.29)<1]=.17
    for j in range(13):
        px,py = U(-.56,.56,2)
        r = np.hypot((xx-px)/U(.04,.17),(yy-py)/U(.056,.22))
        tissue[(r<1)&(rad<.86)] *= U(.4,1.65)
    tissue *= 1+.14*gaussian_filter(Z(size=x.shape),.66)
    tissue = gaussian_filter(tissue,.34)
    phase = U(-2,2) + U(-1,1)*xx+U(-1,1)*yy+.29*np.cos(4*xx+yy)
    obj = tissue*np.exp(1j*phase)
    def blur(z):
        return gaussian_filter(z,.95)
    scout = blur(obj * (1+.11*np.sin(7*x+U(-3,3)))) * np.exp(.09j*Z()) + .009*noise(x.shape)
    # Hardware loop gains fixed across poses
    angle = (np.arange(c)*2*np.pi/c+U(-.4,.4)+Z(size=c)*.05)[:,None,None]
    amp = (U(.8,1.2,(c,1,1))*np.exp(1j*U(-3,3,(c,1,1))))
    def sensitivities(X,Y):
        u,v = np.cos(angle),np.sin(angle)
        a,b = X*u+Y*v,Y*u-X*v
        s = amp*np.exp(1j*(wind*b+2*a*b+1.2*a)) / ((a-.54)**2+b*b+.032)
        return s/np.linalg.norm(s,axis=-3,keepdims=True)
    ref = sensitivities(x,y)
    ky = np.sort(np.r_[f[::2],[-3,-1,1,3]])
    rng.shuffle(ky)
    l=len(ky)
    time = np.arange(l)/l
    def trace():
        p = U(-3,3)
        if mode==0:
            return U(-1,1,5).repeat(4)
        if mode==1:
            return .7*np.sign(np.cos(9*time+p))+.24*np.sin(20*time+p)
        if mode==2:
            return .93*np.sin(14*time+p)
        return .58*np.sin(7*time+p)+.34*np.sin(22*time-p)+.08*Z(size=l)
    theta = np.deg2rad(tilt)*trace()
    cs,sn = np.cos(theta),np.sin(theta)
    shift = move*np.stack([trace(),trace()],1)
    moving = np.stack([sensitivities(a*x-b*y+h,b*x+a*y+k) for a,b,(h,k) in zip(cs,sn,shift)])
    nominal = np.stack(np.broadcast_arrays(f[:,None],ky[None,:]),-1)
    trj = np.stack((f[:,None]*cs+ky*sn,-f[:,None]*sn+ky*cs),-1)
    inds, offsets, targets = geometry(torch.tensor(trj,dtype=torch.float32))
    targets = targets.numpy()
    # smooth state-dependent global, shim and focal components, in Hz
    basis = np.stack([np.ones_like(x),xx,yy,.5*xx*yy,.35*(xx**2-yy**2),.28*(xx**2+yy**2)])
    field = hz*np.einsum('lb,byx->lyx',np.stack([trace() for _ in basis],1),basis)
    for j in [-1,1]:
        lobe = np.exp(-((x-j*U(.08,.21))**2+(y-U(-.28,.24))**2)/(2*U(.062,.115)**2))
        field += bump*trace()[:,None,None]*lobe
    field = np.clip(field,-65,65)
    times = np.array([.002,.006,.015,.026,.038])
    low = field[:,::2,::2]
    size = low.shape
    mag = np.abs(scout[::2,::2])
    snr = (.14+mag)*U(.75,1.25,size)
    intercept = U(-np.pi,np.pi,size)
    navphase = intercept[:,None]+2*np.pi*times[None,:,None,None]*low[:,None]
    navphase += (rng.random(navphase.shape)<bad)*U(-np.pi,np.pi,navphase.shape)
    nav = snr[:,None]*np.exp(1j*navphase)+.095*noise(navphase.shape)
    nav *= (rng.random(size)>.08)[:,None]
    scan = dict(nav=nav, times=times, te=np.array(te), scout=scout, reference=ref,
                moving=moving, xy=xy, offsets=offsets.numpy(), targets=targets,
                sigma=np.array(sigma))
    def encode(k, coils):
        axis = np.exp(-2j*np.pi*k.transpose(1,0,2)[...,None]*f/n)
        plane = (axis[:,:,1,:,None]*axis[:,:,0,None,:]).reshape(l,n,-1)/n
        return (plane@coils.reshape(-1,c,n*n).transpose(0,2,1)).transpose(2,1,0)
    true = encode(targets.astype(float), ref*obj)
    signal = encode(trj, moving*(obj*np.exp(2j*np.pi*te*field))[:,None])
    phase_ramp = np.exp(2j*np.pi*(nominal*shift).sum(-1))
    raw = signal/phase_ramp + sigma*noise(signal.shape)
    return scan, (field, tissue, true, raw*phase_ramp, inds)
