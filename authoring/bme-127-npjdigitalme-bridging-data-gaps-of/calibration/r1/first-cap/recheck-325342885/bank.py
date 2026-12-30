import numpy as np
import torch
from torch.nn import functional as F
from models import LSTMBasedModel, AutoregressiveDecoder, ConditionLinearDiscriminator

families = ('perfusion', 'desaturation', 'renal', 'fever', 'sensor_drift', 'monitor_gaps')


SEED_OFFSET = 325342885


def cohort(i):
    r = np.random.default_rng(730901 + SEED_OFFSET + 101*i)
    f = i % 6
    k = 16
    m = [17, 31, 64][i % 3]
    e = r.normal(size=(m, [2, 13, 32][i % 3]))
    target = 2 + (7*i+3) % (m-2)
    e[0] = e[1] = e[target]
    similarity = (e @ e[target])/np.linalg.norm(e, axis=1)
    similarity[target] = -np.inf
    ids = np.argsort(-similarity, kind='stable')[:k].copy()
    n = r.integers(40,49,k)
    n[:2] = [40,48]
    deaths = np.rint(n*r.uniform(.18,.36,k)).astype(int)
    deaths[:2] = [6,18]
    d = np.repeat(np.arange(k), n)
    y = (np.arange(len(d)) < np.repeat(n.cumsum()-n+deaths,n)).astype(float)
    z = r.normal(size=(len(d),5)).clip(-2.5,2.5)
    age = (.65*z[:,0]+.4*y+r.normal(0,.24,k)[d]).clip(-2,1.9)
    demo = np.column_stack((age,z[:,1]>0,z[:,2]+.35*y>0))
    h = np.arange(24)[None,:,None]
    onset = (8 if i < 6 else 17) + 1.6*z[:,3,None,None]
    pulse = np.exp(-((h-onset)/4)**2)
    step = 1/(1+np.exp((onset-h)/2))
    load = (.44*z[:,4]+.20*age+.55*y)[:,None,None]
    x = r.normal(0,.20,(k,1,6))[d] + load*[.65,-.48,-.35,.5,.2,.37]
    x = x + .16*z[:,1,None,None]*np.cos(h/5)*[1,1,0,1,.5,0]
    amp = (.83+.24*z[:,2]+.44*y)[:,None,None]
    shocks = [[1,-1.6,-.2,.6,0,.2],[.6,0,-2,1.3,0,0],
              [.1,-.2,0,.1,0,1.7],[.8,-.3,0,.4,1.4,0],
              [.2,.8,-.7,0,.3,0],[1,-.4,-.8,.5,0,.3]]
    x += amp*shocks[f]*(pulse if f in (0,1,5) else step)
    x += .065*r.normal(size=x.shape)
    if f == 4:
        x += .36*z[:,3,None,None]*(h/23)*[1,0,-1,0,1,0]
    if f == 5:
        sel = z[:,3] > .25
        x[sel,9:17] = x[sel,8:9]
        x[z[:,4]<-.7,:4,5] = 0
    x[:,:,2] = x[:,:,2].clip(-6,1.25)
    x[:,:,5] = x[:,:,5].clip(-1.45,None)
    order = r.permutation(len(d))
    data = tuple(torch.from_numpy(v[order]) for v in (demo,x,y,d+1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(54321+SEED_OFFSET+73*i)
        nets = (LSTMBasedModel(1,3,6,10), AutoregressiveDecoder(20,6),
                ConditionLinearDiscriminator(k+1,1,20,12))
        for net in nets:
            net.double().eval()
    return (e,target,k),ids,data,nets


def reference(data,nets):
    demo,x,y,d = data
    enc,dec,crit = nets
    offsets = torch.zeros(len(x),3,6,dtype=x.dtype,requires_grad=True)
    shifted = x + offsets.repeat_interleave(8,dim=1)
    risk = []
    with torch.no_grad():
        # A unidirectional LSTM emits all next-hour features in order.
        states = enc.ts_encoder(x)[0]
        context = enc.demo_encoder(demo)
        predictions = [dec(torch.cat([context,enc.leaky_relu(h)],1))
                       for h in states[:,:23].unbind(1)]
    for t in (12,24):
        logit, aux = enc.forward_with_hidden(demo,shifted[:,:t],False)
        hidden = enc.predictor[:-1](aux['embed'])
        delta = logit.sigmoid()-y[:,None]
        risk.extend((delta*hidden,delta))
    forecast = torch.stack(predictions,dim=1)-x[:,1:]
    fc = torch.cat([w.mean(1)/3 for w in forecast.split([8,8,7],1)],1)
    acts = []
    hook = crit.predictor[0].register_forward_hook(lambda m,a,v: acts.append(v))
    logits = crit(aux['embed'],logit)
    hook.remove()
    cal,dom = torch.autograd.grad(F.cross_entropy(logits,d,reduction='sum'),(offsets,acts[0]))
    return tuple(v.detach().numpy().copy() for v in
                 (fc,torch.cat(risk,1),-cal.flatten(1),dom))


def trajectory(data, nets):
    """Full-source adaptation path. Never consume candidate values here."""
    demo,x,y,d = data
    enc,dec,crit = nets
    task = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=.009)
    adversary = torch.optim.Adam(crit.parameters(), lr=.013)
    counts = torch.bincount(d)
    history = []
    for t in range(4):
        a = torch.ones_like(y) if not t else 0.35 + 1.3 * (
            ((d-1) >> (t-1)) % 2).double()
        history.append((a.numpy(), reference(data,nets)))
        if t == 3:
            break
        mass = a / counts[d]
        mass = mass / mass.sum()
        adversary.zero_grad()
        with torch.no_grad():
            risk,aux = enc.forward_with_hidden(demo,x,False)
        ce = F.cross_entropy(crit(aux['embed'],risk),d,reduction='none')
        (mass @ ce).backward()
        adversary.step()

        task.zero_grad()
        risk,aux = enc.forward_with_hidden(demo,x,False)
        ce = F.cross_entropy(crit(aux['embed'],risk),d,reduction='none')
        bce = F.binary_cross_entropy_with_logits(risk[:,0],y,reduction='none')
        states = enc.leaky_relu(enc.ts_encoder(x[:,:23])[0])
        context = enc.demo_encoder(demo)[:,None].expand(-1,23,-1)
        mse = (dec(torch.cat((context,states),2))-x[:,1:]).square().mean((1,2))
        (mass @ (bce + .6*mse - .4*ce)).backward()
        task.step()
    return history
