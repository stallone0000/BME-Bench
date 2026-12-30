"""Synthetic first-day ICU records. No patient identifiers or external assets."""
import numpy as np
import torch
import torch.nn.functional as F
from models import LSTMBasedModel, AutoregressiveDecoder, ConditionLinearDiscriminator
from models.tucker_model import TuckERModel
from configs.algo_config import TuckERConfig

# Severity profile over four processes (circulatory, respiratory, renal, febrile),
# onset, duration, chart loss, source heterogeneity, number of retrieved conditions.
REGIMES = [
    ('late shock',       [1.8,.3,.5,.2], 17,5,.08,.35,14),
    ('early hypoxemia',  [.2,1.9,.2,.2],  4,4,.16,.45,15),
    ('rebound fever',    [.4,.3,.1,2.0],  9,3,.12,.50,14),
    ('renal drift',      [.3,.2,1.9,.1], 16,9,.30,.28,16),
    ('mixed failure',    [1.2,1.3,1.1,.7],12,7,.10,.6,15),
    ('sparse ward',      [.3,.8,.7,.4], 14,8,.44,.48,14),
    ('shock recovery',   [2.,.5,.4,.4],  3,4,.11,.25,16),
    ('oxygen relapse',   [.3,1.6,.3,.1],  8,3,.22,.56,15),
    ('febrile shock',    [1.4,.3,.5,1.5],15,5,.18,.50,16),
    ('delayed injury',   [.7,.4,1.5,.1], 20,4,.26,.59,14),
    ('abrupt distress',  [1.,1.7,.3,.0], 19,2,.06,.55,15),
    ('multisite shift',  [.6,.6,.7,.5], 10,6,.30,.85,16),
]

def cohort(index):
    name, profile, center, duration, missing, spread, k = REGIMES[index]
    rng = np.random.default_rng(13571 + 287*index)
    nodes = 46
    n = rng.integers(26, 45, nodes)
    n[0] = 13
    g = np.repeat(np.arange(nodes), n)
    N = len(g)
    age = np.clip(rng.normal(62,16,N),18,94)
    demo = np.c_[(age-60)/18, rng.integers(2,size=N), rng.binomial(1,.3,N)]
    phenotype = rng.gamma(1.6,.6,(nodes,4))
    phenotype /= phenotype.max(1,keepdims=True)
    phenotype[0] = np.asarray(profile)/max(profile)
    t = np.arange(24)[None,:,None]
    peak = center + rng.normal(0,2.6,(N,1,1)) + rng.normal(0,1.2,(nodes,1,4))[g]
    width = duration*rng.uniform(.65,1.45,(N,1,1))
    wave = np.exp(-.5*((t-peak)/width)**2)
    if index in (2,7):
        wave += .85*np.exp(-.5*((t-peak-11)/width)**2)
    severity = rng.lognormal(-.15,.42,(N,1,1)).clip(.18,2.8)
    effect = .58*np.array(profile) + spread*phenotype[g]
    state = (.2+wave)*effect[:,None,:]*severity
    state += rng.normal(0,.12,(N,1,4))
    shock, lung, kidney, fever = state.transpose(2,0,1)
    # Compensatory tachycardia, falling perfusion, oxygen deficit,
    # tachypnea, thermal response and slower filtration changes.
    phys = np.stack([76+16*shock+8*lung+10*fever, 89-15*shock-3*fever,
                     97-5.4*lung-1.1*shock, 16+5*lung+2*shock+2*fever,
                     36.7+.94*fever-.18*shock,
                     1.+.14*demo[:,0,None]+.94*np.cumsum(kidney+.25*shock,1)/12],2)
    scale = np.array([16,14,4,5,.85,1.])
    phys += scale*(rng.normal(0,.31,(N,1,6))+rng.normal(0,spread*.39,(nodes,1,6))[g])
    error = rng.normal(0,[3,3,.8,1,.13,.08],phys.shape)
    for i in range(1,24):
        error[:,i] += .61*error[:,i-1]
    phys = np.clip(phys+error,[35,32,64,5,33,.3],[195,155,100,58,42,8])
    x = (phys - [90,80,95,20,37.2,1.6])/scale
    gaps = rng.random(x.shape) < np.array([missing]*4+[missing+.15,.78])
    if index in (5,9,11):
        start = rng.integers(1,17,N)
        gaps |= ((t >= start[:,None,None]) & (t < start[:,None,None]+5))
    x[gaps] = np.nan
    for j in range(1,24):
        x[:,j] = np.where(np.isnan(x[:,j]), x[:,j-1], x[:,j])
    for j in reversed(range(23)):
        x[:,j] = np.where(np.isnan(x[:,j]), x[:,j+1], x[:,j])
    x = np.nan_to_num(x)
    # Case-control sampling with varied event fractions, disjoint stays.
    risk = (shock+.7*lung+.6*kidney+.2*fever).mean(1)+.32*demo[:,0]+rng.logistic(0,.48,N)
    y = np.zeros(N)
    for j in range(nodes):
        ix = np.flatnonzero(g==j)
        positives = round(n[j]*rng.uniform(.18,.4))
        y[ix[np.argsort(risk[ix])[-positives:]]] = 1
    # Clinical relations from correlated secondary diagnoses and treatments.
    codes = rng.poisson(.4+3*phenotype@rng.random((4,18)))
    shared = codes@codes.T
    np.fill_diagonal(shared,0)
    co = shared/shared.sum(1,keepdims=True)
    meds = (phenotype@rng.random((4,28)) + rng.normal(0,.25,(nodes,28)) > .93).astype(float)
    inter = meds@meds.T
    jac = inter/np.maximum(1,meds.sum(1)[:,None]+meds.sum(1)-inter)
    stats = np.array([np.r_[x[g==j].mean((0,1)), x[g==j].std((0,1))] for j in range(nodes)])
    sim = 1/(1+np.linalg.norm(stats[:,None]-stats,axis=2))
    for rel in [sim,jac]:
        np.fill_diagonal(rel,0)
        rel[rel<np.median(rel)] = 0
    relations = np.stack([co,sim,jac],1)
    # Scramble both condition numbers and patient order.
    order = rng.permutation(nodes)
    perm = rng.permutation(N)
    return (k, int(np.where(order==0)[0][0]), relations[order][:,:,order],
            np.argsort(order)[g[perm]], demo[perm], x[perm], y[perm])

def embed(relations):
    m = len(relations)
    graph = TuckERModel(12, 5, TuckERConfig(m)).double()
    h = torch.arange(m).repeat_interleave(3)
    r = torch.arange(3).repeat(m)
    labels = torch.tensor(relations.reshape(-1,m))
    labels = labels / labels.amax(1,keepdim=True).clamp_min(.001)
    optim = torch.optim.Adam(graph.parameters(),lr=.045)
    for _ in range(40):
        optim.zero_grad()
        graph.loss(graph(h,r),labels).backward()
        optim.step()
    return graph.get_node_embedding().copy()

def checkpoints(k, d, c, x, y):
    net = LSTMBasedModel(1,3,6,10).double()
    dec = AutoregressiveDecoder(20,6).double()
    adv = ConditionLinearDiscriminator(k+1,1,20,12).double()
    opt = torch.optim.Adam([*net.parameters(),*dec.parameters()],lr=.025)
    # Fixed full-batch next-step pretraining. All temporal prefixes in one pass.
    for _ in range(12):
        opt.zero_grad()
        h,_ = net.ts_encoder(x[:,:-1])
        ctx = net.demo_encoder(c)[:,None,:].expand(-1,23,-1)
        pred = dec(torch.cat([ctx,net.leaky_relu(h)],2))
        F.mse_loss(pred,x[:,1:]).backward()
        opt.step()
    opt = torch.optim.Adam(net.parameters(),lr=.012)
    rival = torch.optim.Adam(adv.parameters(),lr=.022)
    w = 1/d.bincount()[d].double()/(k+1)
    for _ in range(10):
        logits, info = net.forward_with_hidden(c,x,False)
        h = info['embed']
        rival.zero_grad()
        loss = F.cross_entropy(adv(h.detach(),logits.detach()),d,reduction='none')
        (loss@w).backward()
        rival.step()
        opt.zero_grad()
        domain = F.cross_entropy(adv(h,logits),d,reduction='none')
        clinical = F.binary_cross_entropy_with_logits(logits[:,0],y,reduction='none')
        ((clinical-.3*domain)@w).backward()
        opt.step()
    return net.eval(),dec.eval(),adv.eval()

def case(i):
    np.random.seed(2471+i)
    torch.manual_seed(4201+i)
    k,target,relations,g,demo,x,y = cohort(i)
    e = embed(relations)
    v = e/np.linalg.norm(e,axis=1)[:,None]
    s = v@v[target]
    s[target] = -np.inf
    ids = np.argsort(-s,kind='stable')[:k]
    remap = np.full(len(e),-1)
    remap[target] = 0
    remap[ids] = np.arange(1,k+1)
    d = remap[g]
    train = d >= 0
    tensors = [torch.from_numpy(a[train]) for a in (d,demo,x,y)]
    nets = checkpoints(k,*tensors)
    return e,target,ids,nets,tuple(a[tensors[0]>0] for a in tensors)
