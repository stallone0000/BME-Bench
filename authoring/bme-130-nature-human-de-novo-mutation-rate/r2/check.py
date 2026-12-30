"""Independent small chromosome check. Sum over whole phase and conversion
histories. Only the joint 64 backbone/offspring configurations are Markov."""
import numpy as np
from itertools import product
from functools import lru_cache
from types import SimpleNamespace
import panel
from generate import draw
from score import score

raw,_,_=draw(2,9)
p=SimpleNamespace(**{k:(v.copy() if k=='tracked' else v[:4].copy()) for k,v in vars(raw).items()})
p.focus[:]=[1,1,1,-1]
p.start[:]=[.31,.62,0,0]
p.bridge[:]=[[-1,-1],[-1,0],[0,-1],[2,1]]
p.parity[:]=[[-1,-1],[-1,1],[0,-1],[1,0]]
p.flip[:]=[[.39,.56],[.3,.4],[.3,.2],[.3,.2]]
p.switch[1:]=.18
p.relay[1:]=.14
p.contrast[1:]=[[0,1],[1,1]]
p.trace[:]=[[0,1],[1,0],[1,1],[0,1]]
p.depth[:]=22
p.valid[:]=True
steps=[-4,-2,-1,1,2,4]
def err(x,y,q):
    return .01/64+(.99*q**abs(x-y)/(1+2*q+2*q*q) if abs(x-y)<=2 else 0.)
@lru_cache(None)
def single(t,c,i,j,tx,bias):
    res=[]
    for e in range(13):
        a,b=p.parents[t,[0,1],[i,j]]//p.unit[t]
        if e:
            side,k=divmod(e-1,6)
            if side: b+=steps[k]
            else: a+=steps[k]
        value=1.
        for l in range(2):
            u,v=p.calls[t,c,l]//p.unit[t]
            if u==0: continue
            q=p.decay[t,c,l]
            d=p.dropout[t,c,l]
            val=0.
            for x,y,w in [(a,b,1-d),(a,a,d/2),(b,b,d/2)]:
                for x1,x2 in set([(u,v),(v,u)]):
                    val+=w*err(x1,x+(0 if l else bias),q)*err(x2,y+(0 if l else bias),q)
            value*=val
        prob=sum(.9 if x*p.unit[t]==p.probe[t,c] else .025 for x in (a,b))/2
        value*=prob**p.support[t,c]*(1-prob)**(p.reads[t,c]-p.support[t,c])
        x=p.desc[t,c]//p.unit[t]
        if x:
            y=[a,b][tx]
            z=err(x,y,.04)
            if e and tx==side:
                d=np.sign(steps[k])
                z=(1-p.recur[t])*z+p.recur[t]*(.82*err(x,y+d,.04)+.18*err(x,y-d,.04))
            value*=z
        res.append(value)
    return np.array(res)

@lru_cache(None)
def local_table(t,state):
    f,r=p.father[t],p.risk[t]
    prior=np.array([1-r]+[r*side*w for side in [f,1-f] for w in [.06,.14,.3,.3,.14,.06]])
    m,b,a=p.mosaic[t],p.slip[t],p.allele[t]
    side=(p.candidate[t]-1)//6
    marker=1.
    for c,s in product(range(2),repeat=2):
        if p.alt[t,c,s]>=0:
            match=(state[2*c+s]==p.phase[t,s])==p.alt[t,c,s]
            marker*=1-p.error[t,c,s] if match else p.error[t,c,s]
    out=np.zeros((2,13))
    for i,j in product(range(2),repeat=2):
        weight=marker*np.prod(np.where([i,j],1-p.orient[t],p.orient[t]))
        for off,w in zip([-1,0,1],[b/2,1-b,b/2]):
            for clone,x in zip([-1,0,1],[1-m,m*a,m*(1-a)]):
                vals=[]
                for c in range(2):
                    pair=(state[2*c]^i,state[2*c+1]^j)
                    k=list(p.tracked).index(c)
                    tx=state[4+k]
                    law=prior.copy()
                    if pair[side]==clone:
                        law*=1-p.fraction[t]
                        law[p.candidate[t]]+=p.fraction[t]
                    vals.append(law*single(t,c,*pair,tx,off)*(1-p.link[t,c] if tx else p.link[t,c]))
                for c in range(2):
                    out[c]+=vals[c]*vals[1-c].sum()*weight*w*x
    return out

states=np.array(list(product(range(2),repeat=6)))
F=np.array(list(product(range(2),repeat=8))).reshape(-1,4,2)
weight=np.ones(len(F))
trans=[]
table=[]
for t in range(4):
    table.append(np.array([local_table(t,tuple(st)) for st in states]))
    for s in range(2):
        x=F[:,t,s]
        y=x^F[:,t-1,s] if t else x
        weight*=np.where(y,p.flip[t,s],1-p.flip[t,s])
        if p.anchor[t,s]>=0:
            weight*=np.where(x==p.anchor[t,s],.955,.045)
        if p.bridge[t,s]>=0:
            weight*=np.where((x^F[:,p.bridge[t,s],s])==p.parity[t,s],.988,.012)
    d=states[:,None]^states
    pr=list(p.switch[t])*2+list(p.relay[t])
    tr=np.where(d,pr,1-np.array(pr)).prod(-1)
    for j,s in product(range(2),repeat=2):
        if p.contrast[t,j,s]>=0:
            tr*=np.where((d[:,:,s]^d[:,:,2+s])==p.contrast[t,j,s],.976,.024)
    trans.append(tr)
def patterns():
    a,b=p.start[:2]
    yield (1-a)*(1-b),np.zeros((4,4),int)
    for s in range(2):
        for i,end,w in [(0,2,a*(1-p.extend[2])),(0,3,a*p.extend[2]),(1,3,(1-a)*b)]:
            pat=np.zeros((4,4),int)
            pat[i:end,2+s]=1
            yield w*(1-p.paternal[i] if s else p.paternal[i]),pat
origin=np.zeros((4,4))
changes=origin.copy()
events=np.zeros((4,2,13))
total=0.
for prob,pattern in patterns():
    D=states[None,:,:4]^pattern[:,None]
    forward=[]
    emission=[]
    event=[]
    for t in range(4):
        local=D[t]^np.tile(F[:,t,None,:],2)
        address=local@[32,16,8,4]+states[:,4:]@[2,1]
        values=table[t][address]
        for k,c in enumerate(p.tracked):
            g=D[t,np.arange(64),2*c+states[:,k+4]]
            values*=np.where(g==p.trace[t,k],.963,.037)[None,:,None,None]
        like=values[:,:,0].sum(-1)
        event.append(values/like[:,:,None,None])
        emission.append(like)
        forward.append(like*(weight[:,None]*prob/64 if not t else forward[-1]@trans[t]))
    total+=forward[-1].sum()
    back=np.ones_like(forward[0])
    for t in reversed(range(4)):
        joint=forward[t]*back
        origin[t]+=joint.sum(0)@(1-D[t])
        events[t]+=(event[t]*joint[:,:,None,None]).sum((0,1))
        if t:
            right=back*emission[t]
            pair=(forward[t-1].T@right)*trans[t]
            changes[t]+=(pair[:,:,None]*(D[t-1,:,None]!=D[t])).sum((0,1))
            back=right@trans[t].T
expected=[origin.reshape(4,2,2)/total,changes.reshape(4,2,2)/total,events/total]
for k,(v,w) in enumerate(zip(panel.run(p),expected)):
    print('max abs error',k,np.max(abs(v-w)))
    np.testing.assert_allclose(v,w,rtol=0,atol=1e-11)
# Check a perfect prediction and invalid outputs against the parent scorer.
p,y,z=draw(1,9)
o=y.astype(float)
d=np.zeros_like(o)
d[1:]=y[:-1]!=y[1:]
e=np.eye(13)[z*p.valid]
def flat():
    return np.concatenate([x.ravel() for x in (o,d,e)])
assert not score(p,y,z,flat())[:6].any()
for v in [np.nan,-.1,1.01]:
    x=flat()
    x[0]=v
    try: score(p,y,z,x)
    except ValueError: pass
    else: raise AssertionError()
print('perfect truth and malformed predictions checked')
