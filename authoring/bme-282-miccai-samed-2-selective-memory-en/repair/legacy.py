import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import ndtr

# size, wall, shortening, focal dysfunction, through-plane drift, blur, noise,
# attenuation span, external contrast, papillary intrusion, motion ghost, hint drift
CASES = [
 (22,6,6,.3,.05,.85,.076,.65,.35,3,.08,1.4),
 (24,4.7,7,.2,.07,1.1,.081,.5,.34,3,.12,1.8),
 (19,8.4,6,.4,.07,.86,.095,.7,.36,4,.07,1.8),
 (26,5,4,.6,.08,1,.09,.8,.31,3,.1,2),
 (22,6,7,.85,.07,.89,.09,.62,.32,4,.1,1.6),
 (21,6,5,.3,.12,.9,.081,.85,.34,3,.18,2.1),
 (23,6,6,.4,.08,1.25,.093,.57,.3,3,.13,1.8),
 (22,7,6,.5,.07,.95,.116,.7,.33,3,.12,1.7),
 (21,6,5,.35,.08,.84,.078,1.22,.34,3,.12,2.2),
 (22,5,6,.5,.06,.83,.075,.6,.22,3,.09,1.9),
 (23,7,6,.55,.09,.91,.082,.72,.34,6,.12,1.9),
 (24,6,7,.6,.09,.91,.089,.65,.32,4,.22,2.3),
]
N = 10
ang = np.arange(48)*np.pi/24
r = np.arange(48)[None,None,:]
tau = 2*np.pi


def study(seed, i, j):
    size, thick, amp, lesion, excursion, blur, noise, width, fat, pap, ghost, bias = CASES[i]
    rng = np.random.default_rng([seed,i,j])
    u = lambda: rng.uniform(0,tau)
    def arc(center, sigma):
        return np.exp((np.cos(ang-center)-1)/sigma**2)
    t = np.arange(33)[:,None]
    phase = t/16 + .032*np.sin(t*.24) + .018*np.sin(t*.51)
    p = phase*tau
    active = (.5-.5*np.cos(p+.32*np.sin(p)))**1.25
    drift = np.sin(t*.18+u())
    base = size + rng.uniform(-1,1) + 1.6*np.cos(2*ang+u())+.61*np.sin(3*ang+u())
    w = thick*(1+.13*np.sin(ang+u())+.11*np.sin(2*ang+u())+.08*np.sin(4*ang+u()))
    defect = arc(u(),.5)
    short = amp*(1-lesion*defect+.13*np.cos(2*ang+u()))
    off = 1.45*drift*np.cos(ang+u()) + 1.05*np.cos(ang+u()+p*.77)
    a = base - short*active*(1+.08*drift)
    # local wall expansion with torsion and slice migration
    m = (2*base+w)*w*(1+excursion*drift + .071*active*np.cos(3*ang+u())
                      +.055*np.sin(ang+p+u()) + .06*active*defect)
    b = np.sqrt(a*a+m)
    inner = a + off
    outer = b + off + .22*np.sin(ang+u()+p)
    truth = np.stack([inner,outer],1)
    # Complex magnitude acquisition, spatially varying receive field, attenuation,
    # partial volume, papillary muscle and displaced readout replica.
    x = r-inner[...,None]
    y = r-outer[...,None]
    drop = arc(u()+.55*np.sin(t*.32),width)*(.66+.28*np.sin(t*.65+u()))
    gain = (1-.89*drop)[...,None]
    ext = fat*(1-.76*arc(u()+.3*drift,.73)+.19*np.cos(3*ang+u()))
    img = .23 + gain*(.56*ndtr(-x/blur)+ext[...,None]*ndtr(y/blur))
    img += .17*ndtr((y-5-.9*np.sin(ang+u())[None,:,None])/1.1)
    for h in (u(), u()):
        img -= (.44*gain*arc(h+.11*np.sin(p),.18)[...,None]
                *ndtr((x+pap)/blur)*ndtr(-x/blur))
    img = np.maximum(.04,img)
    img *= (1+.14*np.cos(ang+u())[None,:,None]+.1*np.sin(t*.36+u())[...,None])
    img = gaussian_filter1d(img,.55,axis=1,mode='wrap')
    img = (1-ghost)*img + ghost*np.roll(img,(8,5),axis=(1,2))
    img += .08*gaussian_filter(rng.standard_normal(img.shape),(.7,.8,.8),mode=('nearest','wrap','nearest'))
    img = np.hypot(img + rng.normal(0,noise,img.shape), rng.normal(0,noise,img.shape))
    hint = truth + bias*(.85*np.sin(.44*t+u())[:,None,:]+.68*np.cos(ang+u()+.15*t)[:,None,:])
    hint += rng.normal(0,.75,(33,2,1)) + 1.35*gaussian_filter1d(rng.normal(size=truth.shape),1,axis=2,mode='wrap')
    hint = np.round(hint*2)/2
    hint[0] = truth[0]
    frames = np.concatenate([phase%1,img.reshape(33,-1),hint.reshape(33,-1)],1).astype('<f4')
    return frames, truth
