"""Site-local polar fundus acquisitions. All distances in detector pixels."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from context import features, broadcast

# blur, noise, vessels, shadow, crescent, cup shift, notch, field error, drift
STRESS = [
    (1.05,.057,10,.45,.09, 0,2.,.10,1.0),  # dense vascular fan
    (1.45,.051, 6,.32,.10, 2,2.,.17,1.1),  # defocus
    ( .88,.077, 5,.36,.09,-3,1.,.09,1.2),  # noisy small cups
    (1.10,.048, 7,.72,.12, 1,2.,.10,1.4),  # sector loss
    (1.12,.055, 6,.41,.36, 0,2.,.14,1.2),  # bright crescent
    (1.02,.059, 5,.36,.12, 5,4.,.10,1.0),  # focal thinning
    (1.25,.053, 7,.46,.09,-4,2.,.20,1.4),  # vignetting
    ( .96,.066, 9,.56,.20, 2,3.,.13,1.3),  # shadow under vessels
    (1.19,.062, 6,.42,.17,-1,3.,.17,1.8),  # head drift
    ( .93,.061, 8,.35,.28, 3,5.,.14,1.2),  # deep notch and halo
    (1.32,.057, 7,.62,.16, 1,3.,.17,1.5),  # blur and attenuation
    (1.16,.071, 9,.49,.22,-2,4.,.18,1.6),  # mixed shift
]
B, A, R = 8, 96, 64


def field(g, sa, sr):
    x = gaussian_filter(g.standard_normal((B,A,R)), (0,sa,sr), mode=('nearest','wrap','reflect'))
    return x/x.std()


def arc(t, width):
    return np.exp((np.cos(t)-1)/width**2)


def marks(g, truth, style):
    l = np.full((B,A,2,R), -1, np.int8)
    r = np.arange(R)+.5
    for b in range(B):
        for k in range(2):
            for y in (0,1):
                start = g.integers(A)
                if style == 2:
                    idx = (start + np.arange(4)*24) % A
                elif style == 1:
                    idx = (start + np.arange(41)) % A
                else:
                    idx = (start + np.arange(23)[g.random(23)>.15]) % A
                pos = truth[b,idx,k] + (1-2*y)*g.uniform(.7,2.8,len(idx))
                if style == 1:
                    l[b,idx,k] = np.where((r-pos[:,None])*(1-2*y)>=0,y,l[b,idx,k])
                else:
                    l[b,idx,k,np.floor(pos).astype(int)] = y
    return l


def federation(seed, regime):
    g = np.random.default_rng([seed, regime])
    blur, noise, nv, shade, halo, shift, notch, bias, drift = STRESS[regime]
    t = np.arange(A)[None,:]*(2*np.pi/A)
    r = np.arange(R)[None,None,:]+.5
    common = g.normal(size=(A//4,R//8))*.48
    family = g.normal(size=common.shape)
    bank = np.array([(-1)**i * family + g.normal(size=common.shape)*.8 for i in range(5)])
    scale = np.array([1.3,.67,.67,.45,.45]+[.31]*8)
    heads = g.normal(size=(5,2,13))*scale*drift
    aux = heads*.5 + g.normal(size=heads.shape)*scale*.83
    for i, style in enumerate([0,0,0,2,1]):
        def rand(a,b):
            return g.uniform(a,b,(B,1))
        def phase():
            return rand(0,2*np.pi)
        def wave(k,amp):
            return rand(.45,1.)*amp*np.cos(k*t+phase())
        # Eccentric contours in a common crop, correlated centre shift.
        off = wave(1,2.1)
        od = rand(38,42)+off+wave(2,2.6)+wave(3,.72)+wave(5,.40)+wave(7,.24)
        oc = rand(19,24)+shift+off+wave(1,2.3)+wave(2,1.9)+wave(4,.65)+wave(6,.45)
        oc += notch*arc(t-phase(),rand(.10,.28))
        truth = np.stack([od,np.minimum(oc,od-3.5)],axis=2)
        sigma = blur*(1 + np.array([i-2, ((i*3+1)%5)-2])*.052 + g.uniform(-.026,.026,2))*[1.,1.16]
        mixing = np.array([[.83,.19,.38],[.56,.67,.91],[.11,.88,.27]])
        mixing += g.normal(size=(3,3))*.035
        att = (1-shade*arc(t-phase(),rand(.28,.67)))[:,:,None]
        att = att*np.exp(bias*field(g,9.,12.))
        disc = ndtr((od[:,:,None]-r)/sigma[0])
        cup = ndtr((truth[:,:,1,None]-r)/sigma[1])
        disc += halo*arc(t-phase(),.85)[:,:,None]*np.exp(-.5*((r-od[:,:,None]-4)/2.1)**2)
        blood = np.zeros_like(disc)
        for _ in range(nv):
            angle = (t-phase())[:,:,None] + rand(-.009,.009)[:,:,None]*r
            angle += .083*np.sin(r/7+phase()[:,:,None])
            blood -= rand(.32,1.25)[:,:,None]*arc(angle,rand(.021,.067)[:,:,None])
        latent = np.stack([disc,cup,blood],-1)
        latent *= att[...,None]
        for k in range(3):
            latent[...,k] += bias*field(g,6,10) + noise*.58*field(g,.74,1.35)
        image = latent @ mixing.T + noise*g.normal(size=latent.shape)
        x = features(image,common,bank[i],style)
        local = np.stack([heads[i],aux[i]])
        remote = broadcast(common,bank,heads,[50,99,320,320,100],i)
        # Simulate low resolution trunk errors plus a scanner-dependent offset.
        optimum = local + (remote-local)*g.uniform(.05,.95,local.shape)
        base = truth - x @ (.78*optimum[0]+.22*optimum[1]).T
        # Common field displacement (decentration, small elliptic stretch).
        base += (wave(1,2.15)+wave(2,.85))[...,None]
        base += g.normal(size=(B,1,2))*.62
        base += g.normal(size=base.shape)*.045
        yield dict(image=image, sigma=sigma, mixing=mixing, x=x, base=base,
                   local=local, remote=remote, labels=marks(g,truth,style)), truth
