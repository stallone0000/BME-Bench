import numpy as np
import torch
from acquisition import scanner

# packets, length, width, central period, coherence, slow fraction,
# site leakage, physiological variance, sensor sd, fine retention, stress
SITES = [
 (24,6,5,11.,13,.43,.23,.17,.014,.42,'drift'),
 (28,6,4, 9.,18,.38,.30,.18,.013,.46,'spin'),
 (27,5,6,10.,11,.29,.21,.27,.015,.32,'stripe'),
 (25,6,5, 8.,23,.32,.26,.15,.012,.35,'burst'),
 (30,5,5, 7.,14,.28,.22,.21,.015,.39,'switch'),
 (26,6,4,10.,22,.25,.31,.23,.016,.50,'stripe'),
 (25,5,6, 9.,16,.38,.34,.12,.014,.41,'spin'),
 (28,6,5, 8.5,12,.46,.19,.31,.014,.35,'switch'),
 (24,5,4, 7.5,22,.40,.25,.16,.015,.40,'drift'),
 (29,6,6, 9.5,17,.40,.26,.25,.013,.38,'burst'),
 (26,6,5, 7.5,15,.33,.28,.24,.015,.44,'stripe'),
 (30,5,4, 8.,11,.24,.29,.19,.016,.33,'switch'),
]


def pearson(x, length, width):
    return torch.tensor(np.stack([np.corrcoef(x[i*length:(i+width)*length].T)
                                  for i in range(len(x)//length-width+1)]))


design = SITES

def make(site, model):
    p, l, w, period, tau, slow, bleed, phys, noise, keep, kind = SITES[site]
    rng = np.random.default_rng(38052 + site * 181 if kind == "stripe" else 843163 + site * 307)
    noise *= 1.7
    n, k = 16, p-w+1
    a = np.arange(p*l)
    clock = a + np.cumsum(rng.choice([0,1,2],size=len(a),p=[.86,.10,.04]))
    d = clock[:,None]-clock
    kernel = (slow*np.exp(-.5*(d/5)**2) +
              (1-slow)*np.cos(2*np.pi*d/period)*np.exp(-.5*(d/tau)**2)
              + .008*np.exp(-.5*(d/1.4)**2) + .0008*np.eye(p*l))
    # Four correlated systems, including transient signed network coupling.
    signals = np.linalg.cholesky(kernel) @ rng.normal(size=(p*l, n+5))
    state = np.tanh((a-p*l*rng.uniform(.33,.66))/(2 if kind=='switch' else 10))
    load = rng.uniform(.53,.86,n)
    x = signals[:, :n]*np.sqrt(1-load**2) + signals[:, n:n+4].repeat(4,1)*load
    x[:, :8] += .39 * signals[:, -1:] * np.column_stack([np.ones((len(a),4)), np.tile(state[:,None],4)])
    x *= rng.uniform(.6,1.4,n)
    packets = x.reshape(p,l,n)
    mean, sd = packets.mean(1), packets.std(1)
    target = pearson(x,l,w)
    i = np.linspace(0,1,k)
    envelope = .3 + .7*np.exp(-((i-rng.uniform(.25,.75))/.17)**2)
    if kind == 'drift':
        envelope = .25+.75*i
    if kind == 'spin':
        envelope = (.25+.75*(np.sin(i*17)>0))*1.
    profile = rng.normal(size=(2,n))
    q = np.stack([np.outer(v,v) for v in profile])
    nuisance = phys*(envelope[:,None,None]*q[0] + (1-envelope[:,None,None])*q[1])+.05*np.eye(n)
    perm = np.eye(n)[rng.permutation(n)]
    mixing = np.eye(n)+bleed*envelope[:,None,None]*(perm-np.eye(n))
    mix, nuis = torch.tensor(mixing),torch.tensor(nuisance)
    # Nominal residual motion power from calibration plus a session fluctuation.
    qmotion = torch.tensor(np.outer(profile[0],profile[0]))
    motion = (.25+.30*torch.tensor(envelope[:,None,None]))*qmotion
    shift = np.sin(i*rng.uniform(10,20)+rng.uniform(-3,3))
    power = torch.tensor(.5+.27*shift+.17*rng.uniform(-1,1,k))
    measured = scanner(target,mix,nuis+motion*power[:,None,None])
    ideal = model(measured)
    # Independent polarity conventions in locally refitted component maps.
    polarity = torch.tensor(rng.choice([-1.,1.],size=(k,8))).repeat_interleave(2,1)
    archive = model(measured * polarity[:,:,None] * polarity[:,None,:])
    rec = dict(mean=torch.tensor(mean),sd=torch.tensor(sd),length=l,width=w,
               kernel=torch.tensor(kernel),mixing=mix,nuisance=nuis,sigma=noise,motion=motion)
    for key, y, prob in zip(('fine','coarse'),archive,(keep*.47,.52)):
        mask = rng.random(y.shape)<prob
        if kind=='stripe':
            mask[:,site % y.shape[1]::5] = False
        if kind=='burst':
            mask[k//2:k//2+2] &= rng.random(mask[k//2:k//2+2].shape)<.5
        rec[key] = torch.where(torch.tensor(mask),y+torch.tensor(rng.normal(size=y.shape))*noise,torch.nan)
    rec["pilot_sd"] = .24
    rec["pilot"] = torch.tensor(packets[:,0]+rec["pilot_sd"]*rng.normal(size=(p,n)))
    return rec, (pearson(x,l,2), target, ideal, power)
