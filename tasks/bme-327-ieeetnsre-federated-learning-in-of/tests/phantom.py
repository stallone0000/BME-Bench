"""Envelope-domain forearm array and delayed visuomotor plant."""
import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d

N, T = 8, 1200
# Subject rotation, gain, contact CV, coactivation, pops, lift, lag, fatigue, guidance
PROFILES = [
 (.12,.10,.08,.09,12,2,3,.09,.18),
 (.24,.10,.08,.09,10,2,2,.09,.23),
 (.12,.20,.10,.07,10,2,3,.08,.16),
 (.15,.12,.22,.07,12,2,2,.10,.12),
 (.14,.09,.09,.16,12,2,3,.08,.20),
 (.16,.10,.08,.07,31,3,3,.10,.18),
 (.14,.10,.10,.08,14,7,2,.10,.16),
 (.12,.10,.09,.08,10,2,7,.11,.21),
 (.16,.10,.09,.08,12,2,3,.25,.20),
 (.15,.12,.12,.09,14,3,3,.13,.04),
 (.19,.14,.14,.11,19,4,4,.14,.11),
 (.16,.12,.13,.12,20,5,5,.18,.08),
]


def wave(rng, shape, width):
    z = gaussian_filter1d(rng.normal(size=shape), width, axis=1, mode='wrap')
    return z / np.std(z, axis=1, keepdims=True)


def trajectory(rng):
    t = np.arange(T)[:, None] / 60
    phase = rng.uniform(0, 2*np.pi, (N, 1, 4))
    x = np.sin(2*np.pi*t*[.10, .25, .15, .35] + phase)
    return (x.reshape(N,T,2,2) @ [6., 3.]) * np.minimum(t, 1)


def anatomy(rng):
    # Proximal/distal rows on a circumferential array.
    a = np.tile(np.arange(16)*np.pi/8, 4)
    z = np.repeat(np.linspace(-1,1,4),16)
    phi = a * rng.choice([-1,1]) + rng.uniform(-np.pi,np.pi)
    phi += .55*np.sin(2*a + rng.uniform(-np.pi,np.pi)) + .15*z
    strength = rng.uniform(.018,.024)*(1+.22*np.cos(3*a+rng.uniform(0,6)))
    return phi, strength, .45+.06*np.sin(2*a+rng.uniform(0,6))+.02*z


def subject(rng, common, p):
    phi, strength, tone = common
    rotation, gain, contact = p[:3]
    offset = rng.normal(size=(N,1))
    offset = (offset-offset.mean())/offset.std()
    theta = phi + offset*rotation + rng.normal(size=(N,64))*.09
    scale = np.exp(gain*rng.normal(size=(N,1)) + contact*rng.normal(size=(N,64)))
    mixing = np.stack([np.cos(theta),np.sin(theta)],-1)*(strength*scale)[...,None]
    base = tone * np.exp(.07*rng.normal(size=(N,64)))
    drive = 1 + .23*rng.normal(size=(N,64))
    # Short high-gain patches recruit accessory muscle groups during assistance.
    extra = np.zeros_like(mixing)
    patches = np.zeros((N,64,6))
    for i in range(N):
        sites = rng.permutation(64)[:18]
        for g,idx in enumerate(sites.reshape(6,3)):
            angle = rng.uniform(0,2*np.pi)
            extra[i,idx] = rng.uniform(.028,.055)*np.array([np.sin(angle),np.cos(angle)])
            patches[i,idx,g] = rng.uniform(.8,1.2,3)
    return mixing,base,drive,extra,patches


def sensors(rng, subj, p, test):
    _,base,drive,_,patches = subj
    noise = uniform_filter1d(rng.normal(size=(N,T,64)),15,axis=1)*.065
    f = .65*wave(rng,(N,T,1),30)+.35*wave(rng,(N,T,1),6)
    noise += base[:,None,:] + drive[:,None,:]*p[3]*np.tanh(f)
    noise += rng.normal(size=(N,1,64)) * (.017 if test else .008)
    # Loss of support changes loading at the high-impedance sites.
    tremor = wave(rng,(N,T,6),2)
    drift = wave(rng,(N,T,6),35)
    if test:
        fluctuation = .43*tremor + .66*drift
    else:
        fluctuation = .018*tremor + .032*drift
    noise += fluctuation @ patches.swapaxes(1,2)
    contact = np.ones_like(noise)
    for i in range(N):
        for j in range(p[4]+p[5]):
            c = rng.integers(64)
            if j < p[4]:
                length = rng.integers(8,65)
                start = rng.integers(T-length)
                noise[i,start:start+length,c] += rng.uniform(.6,1.8)*np.hanning(length)
            else:
                start = rng.integers(50,T-120)
                contact[i,start:start+rng.integers(120,550),c] = .03
    return noise,contact


def calibration(rng, subj, p, assisted):
    reference = trajectory(rng)
    gap = np.zeros_like(reference)
    pos = np.zeros_like(reference)
    for k in range(T-1):
        gap[:,k] = reference[:,k]-pos[:,k]
        pos[:,k+1] = pos[:,k]+gap[:,k]/30
    gap[:,-1] = reference[:,-1]-pos[:,-1]
    if assisted:
        angle = rng.uniform(0,np.pi,(N,1))
        axis = np.stack([np.sin(angle),np.cos(angle)],-1)
        gap -= (1-p[8]) * axis * np.sum(gap*axis,axis=-1,keepdims=True)
        pos = reference-gap
    drive = np.roll(2*gap,-1,axis=1)
    drive[:,-1] = drive[:,-2]
    # Anticipation varies across calibration trials. Recruitment is rectified.
    lag = rng.integers(-3,5)
    cmd = uniform_filter1d(np.roll(drive,lag,axis=1),15,axis=1,mode='nearest')
    noise,contact = sensors(rng,subj,p,False)
    s = (noise + cmd @ (subj[0]+subj[3]).swapaxes(1,2)).clip(0,2.5)*contact
    return s.transpose(0,2,1), reference.transpose(0,2,1), pos.transpose(0,2,1)


def rollout(rng, subj, p, global_w, local_w):
    # Two counterfactual cursor trajectories, same subjects and disturbances.
    r = trajectory(rng)
    noise,contact = sensors(rng,subj,p,True)
    mixing = subj[0]
    w = np.stack([np.broadcast_to(global_w,local_w.shape),local_w])
    pos = np.zeros((2,N,T+1,2))
    intent = np.zeros_like(pos)
    speed = np.empty_like(pos[:,:,:-1])
    signals = np.empty((2,N,T,64))
    history = np.zeros((2,N,T+24,2))
    running = np.zeros((2,N,2))
    fatigue = 1 - p[7]*np.arange(T)/T
    lag = p[6]
    for k in range(T):
        gap = r[:,k] - pos[:,:,k]
        intent[:,:,k+1] = gap*2
        history[:,:,k+24] = intent[:,:,k+1]
        running += history[:,:,k+24-lag] - history[:,:,k+9-lag]
        signal = np.einsum('nca,bna->bnc',mixing,running)*(fatigue[k]/15)
        envelope = (noise[:,k]+signal).clip(0,2.5)*contact[:,k]
        signals[:,:,k] = envelope
        speed[:,:,k] = np.einsum('bnac,bnc->bna',w,envelope)
        pos[:,:,k+1] = pos[:,:,k] + speed[:,:,k]/60
    return speed,intent,pos,r,signals
