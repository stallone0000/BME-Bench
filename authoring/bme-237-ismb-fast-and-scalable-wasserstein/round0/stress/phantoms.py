import numpy as np
import torch
from scipy.special import ndtr, expit
from panel.layers import cayley
from panel.geometry import Geometry

# blur, spill, event scale, log midpoint, cooperativity, response, rank texture, polarity dispersion
REGIMES = [
    (.14,.15,3800, .00,1.35,1.65,1.00,.14),
    (.24,.15,4300,-.15,1.50,1.80,1.10,.16),
    (.17,.40,4500, .10,1.55,1.70, .95,.20),
    (.18,.20,2750, .00,1.40,1.55, .90,.18),
    (.16,.24,3800,-.58,1.70,1.72,1.05,.12),
    (.19,.19,3900, .55,1.45,1.70, .95,.14),
    (.17,.18,4200,-.10,2.25,1.52, .90,.13),
    (.16,.22,4500, .10, .92,1.95,1.00,.19),
    (.18,.21,3400,-.20,1.55,1.35,1.25,.10),
    (.19,.22,4400, .20,1.44,2.10,1.00,.16),
    (.16,.28,4300, .00,1.60,1.76,1.32,.26),
    (.21,.30,4100, .18,1.80,1.66,1.05,.22),
]


def readout(model, p, step):
    cells = model.transport(step[:, ::2])
    with torch.no_grad():
        signal = -model.phi(torch.from_numpy(cells.reshape(-1,48))).numpy()
    values = np.stack([signal.reshape(cells.shape[:-1]),
                       np.einsum('gnkd,gd->gnk', cells, p['reporter']) + p['bias'][:,None,None]], 2)
    c = ndtr((p['edge'][:,None,:,None,:] - values[...,None]) /
             p['sigma'][:,None,:,None,None]).mean(3)
    mix = np.einsum('ij,gjpk->gipk', p['mix'], c)
    return np.diff(mix, axis=-1, prepend=0., append=1.).clip(0,1)


def generate(root, regime):
    r = np.random.default_rng([root, regime])
    blur, spill, events, mid, coop, size, texture, flip = REGIMES[regime]
    g,n = 160,40
    a = r.normal(size=(48,48))*.11
    q = cayley(torch.tensor(a)).numpy()
    contrast = r.uniform(.6,1.5,24)
    contrast /= np.linalg.norm(contrast)
    row = np.outer(contrast, [-1.,1.]).ravel()/np.sqrt(2)
    b = np.r_[0., -row[1:]/(1+row[0])][None,:]
    center = r.uniform(6.0,7.5,48)
    p = {}
    for i,(w,offset) in enumerate([(a,-q@center),(b,np.zeros(1))]):
        p[f'layers.{i}.weight'] = w
        p[f'layers.{i}.alpha'] = np.array(np.linalg.norm(w))
        p[f'layers.{i}.bias'] = offset
    rank = (np.arange(n)+.5)/n
    base = r.uniform(.80,1.40,(g,1)) + rank*r.uniform(2.55,3.25,(g,1))
    signs = r.choice([-1.,1.],(g,1,24))
    polarity = signs*np.where(r.random((g,n,24))<flip,-1.,1.)
    magnitude = r.lognormal(0,.35,(g,n,24))*contrast
    delta = polarity*magnitude*(base/(magnitude@contrast))[...,None]
    common = r.normal(0,.26,(g,n,24)) + r.normal(0,.4,(g,1,24))
    marker = (common[...,None]+delta[...,None]*np.array([1,-1]))/np.sqrt(2)
    raw = center + marker.reshape(g,n,48)@q
    perm = r.random((g,n)).argsort(1)
    p['x'] = raw[np.arange(g)[:,None],perm]
    guide = (signs.reshape(g,24)*contrast)[:,:,None]*np.array([1,-1])/np.sqrt(2)
    guide = guide.reshape(g,48)@q + r.normal(0,.09,(g,48))
    p['reporter'] = guide/np.linalg.norm(guide,axis=1,keepdims=True)
    p['bias'] = 1.1-p['reporter']@center
    p['dose'] = np.exp(np.linspace(-2.,2.,9))
    p['edge'] = np.linspace(.65,6.25,23) + r.uniform(-.25,.25,(g,2,1))
    p['sigma'] = blur*r.uniform(.8,1.25,(g,2))
    weights = np.array([[.46,.39,.12,.03,0],[.03,.22,.50,.22,.03],[0,.03,.12,.39,.46]])
    weights = (1-spill)*weights+spill*.20
    weights *= r.uniform(.90,1.10,weights.shape)
    p['mix'] = weights/weights.sum(1,keepdims=True)
    # Smooth phenotype-dependent saturation, midpoint and Hill slope.
    wave = np.cos(np.pi*rank[:,None]*np.arange(1,7))
    coeff = r.normal(size=(g,3,6))*[.20,.105,.068,.042,.023,.012]
    coeff *= texture
    intercept = r.normal(size=(g,3,1))*np.array([.13,.32,.18])[None,:,None]
    intercept += np.array([np.log(size),mid,np.log(coop)])[None,:,None]
    intercept[:,0] = intercept[:,0].clip(-.2,1.1)
    scale = np.ones((g,1,1))
    for _ in range(60):
        amp, offset, slope = (intercept+scale*(coeff@wave.T)).transpose(1,0,2)
        step = np.exp(amp[:,None])*expit(np.exp(slope[:,None])*(np.log(p['dose'])[None,:,None]-offset[:,None]))
        bad = (np.max(step,axis=(1,2)) > 5.7) | (np.min(np.diff(base[:,None]+step,axis=2),axis=(1,2)) < .008)
        if not bad.any():
            break
        scale[bad] *= .90
    step = np.take_along_axis(step,perm[:,None],axis=2)
    model = Geometry(p)
    assert np.max(abs(model.score-np.take_along_axis(base,perm,1)))<1e-10
    assert model.transport(step).min()>0 and not bad.any(), (model.transport(step).min(),bad.sum())
    prob = readout(model,p,step)
    counts = r.integers(int(events*5.0),int(events*9.0),prob.shape[:-1])
    p['counts'] = r.multinomial(counts,prob)
    return p,step,prob,model
