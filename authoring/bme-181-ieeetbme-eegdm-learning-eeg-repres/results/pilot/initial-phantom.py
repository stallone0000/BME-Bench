"""Offline forward model. The random trace and truth stay in the verifier."""
import numpy as np
import torch

# dominant rhythm, chirp, patch loss, AR, noise, motion, clock, contact, dwell, focus
REGIMES = [
    (9,   .5, .22,  .30, 1.0, 1.1, 2, .35, 2, 1.0),
    (10, 1.8, .41,  .45, 1.0, 1.4, 3, .45, 3, 1.1),
    (8,   .7, .30,  .78, 1.1, 1.8, 1, .42, 4, 1.0),
    (11, 1.2, .52,  .20, 1.1, 1.5, 5, .61, 2, 1.3),
    (9,  2.4, .38, -.28, 1.2, 2.5, 4, .48, 3,  .9),
    (8,  1.8, .46,  .54,  .9, 2.6, 6, .72, 4, 1.2),
    (12,  .5, .28,  .69, 1.2, 1.1, 2, .62, 3, 1.5),
    (10,  .9, .56,  .34, 1.1, 2.0, 4, .52, 4,  .8),
    (11, 2.5, .36,  .40,  .9, 3.2, 6, .74, 2, 1.5),
    (8,   .6, .49,  .68, 1.0, 1.3, 5, .65, 3, 1.4),
    (10, 1.5, .51, -.15, 1.3, 2.6, 3, .75, 4,  .9),
    (9,  2.2, .41,  .58, 1.2, 3.0, 5, .69, 3, 1.3)
]


def normalize(x):
    return x/x.sum(-1, keepdims=True)


def clocks(rng, P, dwell):
    duration = np.empty((2,4,4,5))
    jump = rng.uniform(.1, 1., (2,4,4,4))
    for s, a, b in np.ndindex(2,4,4):
        jump[s,a,b,a] = 0
        jump[s,a,b,(b+s+1)%4] *= 3
        center = 1 + ((dwell + a + 2*b + s) % 5)
        duration[s,a,b] = .015 + np.exp(-.5*((np.arange(1,6)-center)/.52)**2)
    jump, duration = normalize(jump), normalize(duration)
    start = normalize(rng.uniform(.2, 1., 16)).reshape(4,4)
    a, b = divmod(rng.choice(16, p=start.ravel()), 4)
    left, right = rng.choice(5, p=duration[0,a,b]), rng.choice(5, p=duration[1,b,a])
    path = []
    for _ in range(P):
        path.append((a,b))
        na = a if left else rng.choice(4, p=jump[0,a,b])
        nb = b if right else rng.choice(4, p=jump[1,b,a])
        left = left-1 if left else rng.choice(5, p=duration[0,na,b])
        right = right-1 if right else rng.choice(5, p=duration[1,nb,a])
        a,b = na,nb
    return dict(jump=jump, duration=duration, start=start), path


def draw(rng, regime, t, codec, process):
    freq, chirp, loss, corr, scale, motion, slip, fault, dwell, focus = REGIMES[regime]
    P,C,V,D,K,R = 30,8,3,12,20,4
    spec, path = clocks(rng, P, dwell)
    time = np.arange(200)/200
    def pulse(pos, width):
        return np.exp(-.5*((time-pos)/width)**2)
    def wave(f, phase=0):
        return np.sin(2*np.pi*(f*time+chirp*(time-.5)**2)+phase)
    f = freq + rng.uniform(-.4,.4)
    center = rng.uniform(.23,.72)
    shapes = np.array([wave(f),wave(f,1.57),wave(f*.5),
                       wave(5),wave(4,1.57),wave(2.5),
                       wave(1.9*f),wave(1.9*f,1.57),wave(22)*pulse(.5,.16),
                       4*pulse(center,.014)-pulse(center+.07,.05),
                       wave(13)*pulse(center,.12),wave(3)*pulse(center,.19)])
    shapes -= shapes.mean(1, keepdims=True)
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True)
    # Separate subject calibration. Balanced pairs keep the intercept negligible.
    a = rng.normal(size=(P*C//2,12)) @ shapes + rng.normal(0,.06,(P*C//2,200))
    cal = np.vstack((a,-a)).reshape(-1,C,200).transpose(1,0,2).reshape(C,-1)
    _, pca, scaler = codec.pca_encoder(cal)
    U = pca.components_
    scalp = np.arange(C)*2*np.pi/C
    poles = rng.uniform(0,2*np.pi,(D,1))
    lead = np.exp(1.45*np.cos(scalp-poles))
    lead -= lead.mean(1,keepdims=True)
    atoms = np.einsum("dc,dk->ckd",lead,shapes @ U.T)
    B = np.linalg.qr(atoms.reshape(C*K,D))[0].reshape(C,K,D)
    prior = []
    for n in range(4):
        std = rng.uniform(.43,.87,D)
        std[3*n:3*n+3] = np.array([16.,13.,10.])*(focus if n==3 else 1.)
        rot = np.linalg.qr(np.eye(D) + rng.normal(0,.065,(D,D)))[0]
        prior.append((rot * std**2) @ rot.T)
    prior = np.array(prior)
    s = np.array([np.linalg.cholesky(prior[n]) @ rng.normal(size=D) for n,h in path])
    z = np.einsum('pd,ckd->pck',s,B)
    x = process.q_sample(torch.from_numpy(z[None]),torch.tensor([t]),
                         noise=torch.from_numpy(rng.normal(size=z[None].shape)))[0].numpy()
    y = z @ U
    mix = np.tile(np.eye(C),(4,V,1,1))
    for h in range(4):
        for v in range(V):
            ref = np.roll(np.eye(C),1+v,axis=0)
            mix[h,v] -= (.32+.12*v)*ref
            if h:
                mix[h,v] = np.roll(mix[h,v], h-2, axis=0)
                mix[h,v,(np.arange(C)+v+h)%3==0] *= -1
                mix[h,v] *= 1 - fault*rng.random((C,1))
    delay = rng.integers(-slip,slip+1,(4,V))
    gain = np.array([1.,1.,rng.uniform(.8,1.2)])
    rho = rng.uniform(corr-.1,corr+.1,(V,C))
    sigma = scale*rng.uniform(2.7,4.4,(V,C))
    masks = rng.random((4,V,C,200)) > loss*.6
    for j,v,c in np.ndindex(4,V,C):
        i = rng.integers(121)
        if v==1 or rng.random()<loss:
            masks[j,v,c,i:i+80] = False
        if rng.random() < loss*.38:
            masks[j,v,c] = False
    pattern = rng.integers(4,size=P)
    artifact = np.empty((V,C,200,R))
    art = np.stack([pulse(.28,.088),wave(50),wave(29)*pulse(.7,.09),shapes[9]*4])
    for v in range(V):
        artifact[v] = np.einsum('rt,cr->ctr',art,rng.normal(size=(C,R)))
    color = motion*rng.uniform(.4,1.8,(4,R,1))*np.eye(R)
    color += rng.normal(0,.15,(4,R,R))
    noise = rng.normal(size=(P,V,C,200))*sigma[None,:,:,None]
    noise[...,1:] *= np.sqrt(1-rho**2)[...,None]
    for i in range(1,200):
        noise[...,i] += rho*noise[...,i-1]
    views = noise
    for p,(_,h) in enumerate(path):
        views[p] += artifact @ (color[h] @ rng.normal(size=R))
        for v in range(V):
            k = delay[h,v]
            src = slice(max(-k,0),200-max(k,0))
            dst = slice(max(k,0),200-max(-k,0))
            views[p,v,:,dst] += gain[v]*(mix[h,v] @ y[p,:,src])
    views *= masks[pattern]
    spec.update(B=B,basis=U,prior=prior,mix=mix,gain=gain,delay=delay,rho=rho,
                sigma=sigma,masks=masks,pattern=pattern,artifact=artifact,color=color)
    # Use the fixed physical gain and zero intercept in both arms.
    scaler.mean_.fill(0)
    scaler.scale_.fill(10)
    pca.mean_.fill(0)
    return spec, views, x, s, pca, scaler
