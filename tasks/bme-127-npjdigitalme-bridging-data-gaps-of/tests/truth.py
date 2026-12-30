import torch
import torch.nn.functional as F
import numpy as np
from models import LSTMBasedModel, AutoregressiveDecoder, ConditionLinearDiscriminator

def models(k):
    return tuple(m.double().eval() for m in (
        LSTMBasedModel(1,3,6,10),AutoregressiveDecoder(20,6),
        ConditionLinearDiscriminator(k+1,1,20,12)))

def measure(net, data):
    enc,dec,crit=net
    demo,x,y,d=data
    x=x.clone().requires_grad_()
    activations=[]
    handles=[layer.register_forward_hook(lambda m,args,out: activations.append(args[0] if m is enc.predictor[-1] else out))
             for layer in (enc.predictor[-1],crit.predictor[0])]
    with torch.no_grad():
        forecasts=torch.stack([dec(enc._embed(demo,x[:,:l])) for l in range(1,24)],1)
    forecast=forecasts.requires_grad_()
    a=[]
    for s in (0,8,16):
        loss=(forecast[:,s:s+8]-x[:,1+s:9+s]).square().mean((1,2))
        a.append(torch.autograd.grad(loss.sum(),forecast)[0].sum(1))
    b=[]
    for l in (12,24):
        pred,hidden=enc.forward_with_hidden(demo,x[:,:l],False)
        loss=F.binary_cross_entropy_with_logits(pred[:,0],y,reduction='sum')
        delta=torch.autograd.grad(loss,pred)[0]
        b.extend([activations[-1]*delta,delta])
    loss=F.cross_entropy(crit(hidden['embed'],pred),d,reduction='sum')
    dx,dc=torch.autograd.grad(loss,(x,activations[-1]))
    for handle in handles:
        handle.remove()
    return [v.detach().numpy() for v in (torch.cat(a,1),torch.cat(b,1),
            -dx.reshape(len(d),3,8,6).sum(2).flatten(1),dc)]

def trajectory(i,data):
    demo,x,y,d=data
    k=int(d.max())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(98231+i)
        enc,dec,crit=net=models(k)
    state=[{key:v.clone() for key,v in m.state_dict().items()} for m in net]
    copt=torch.optim.Adam(crit.parameters(),lr=.013)
    opt=torch.optim.Adam([*enc.parameters(),*dec.parameters()],lr=.009)
    history=[]
    for t in range(4):
        priority=torch.ones(k,dtype=torch.double) if not t else .35+1.30*((torch.arange(k,dtype=torch.double)//2**(t-1))%2)
        history.append((measure(net,data),priority[d-1].numpy()))
        if t==3:
            break
        q=priority[d-1]/d.bincount()[d]/priority.sum()
        with torch.no_grad():
            p,h=enc.forward_with_hidden(demo,x,False)
        copt.zero_grad()
        (q@F.cross_entropy(crit(h['embed'],p),d,reduction='none')).backward()
        copt.step()
        opt.zero_grad()
        p,h=enc.forward_with_hidden(demo,x,False)
        loss=F.binary_cross_entropy_with_logits(p[:,0],y,reduction='none')
        forecast=dec(torch.stack([enc._embed(demo,x[:,:l]) for l in range(1,24)],1))
        mse=(forecast-x[:,1:]).square().mean((1,2))
        adv=F.cross_entropy(crit(h['embed'],p),d,reduction='none')
        (q@(loss+.6*mse-.4*adv)).backward()
        opt.step()
    return state,history

def strata(d,y):
    for j in np.unique(d):
        for label in (0,1):
            mask=(d==j)&(y==label)
            yield mask,mask.sum()/(d==j).sum(),1 if label else 3

def score(w,history,d,y):
    u=1/np.bincount(d)[d]
    scores=[]
    for block in range(4):
        m=p=s=0
        for weights,(arrays,priority) in zip(w,history):
            r=arrays[block]*priority[:,None]
            var=sum(frac**2*(1/b-1/mask.sum())*r[mask].var(0,ddof=1).sum()
                    for mask,frac,b in strata(d,y))
            m=.65*m+(weights-u)@r/np.sqrt(1e-24+var)
            p=p+m
            s+=m@m+.25*(p@p)
        scores.append(float(np.sqrt(s/4)))
    return scores
