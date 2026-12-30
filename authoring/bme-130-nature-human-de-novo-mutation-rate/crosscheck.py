"""Enumerate all two-locus histories and local latent configurations independently."""
from itertools import product
from types import SimpleNamespace
import numpy as np
from phantom import chromosome
import panel

def kernel(v, loc, r):
    diff=abs(v-loc)
    return .01/64 + (.99*r**diff/sum(r**abs(j) for j in range(-2,3)) if diff<=2 else 0.)

def obs(y,a,b,r,d):
    def unordered(x,z):
        return sum(kernel(i,x,r)*kernel(j,z,r) for i,j in set([tuple(y),tuple(y[::-1])]))
    return (1-d)*unordered(a,b) + .5*d*(unordered(a,a)+unordered(b,b))

def local(p,t,s):
    marker=1.
    for k in range(2):
        subtotal=0.
        for err in range(2):
            w=p.flip[t,k] if err else 1-p.flip[t,k]
            for n in range(2):
                bit=s[2*n+k]^p.phase[t,k]^err
                if p.alt[t,n,k]>=0:
                    w*=p.error[t,n,k] if bit!=p.alt[t,n,k] else 1-p.error[t,n,k]
            subtotal+=w
        marker*=subtotal
    prob=0.
    ev=np.zeros((2,13))
    for oa,ob,bias in product(range(2),range(2),(-1,0,1)):
        wt=(p.slip[t]/2 if bias else 1-p.slip[t])*marker
        for k,flag in enumerate([oa,ob]):
            wt*=p.orient[t,k] if flag else 1-p.orient[t,k]
        joint=np.zeros((2,13))
        for n in range(2):
            u=p.unit[t]
            x=p.parents[t,0,s[2*n]^oa]//u
            z=p.parents[t,1,s[2*n+1]^ob]//u
            for e in range(13):
                a,b=x,z
                mass=1-p.risk[t]
                if e:
                    j=(e-1)%6
                    step=[-4,-2,-1,1,2,4][j]
                    mass=p.risk[t]*[.06,.14,.3,.3,.14,.06][j]
                    if e<=6:
                        a+=step
                        mass*=p.father[t]
                    else:
                        b+=step
                        mass*=1-p.father[t]
                if p.desc[t,n]:
                    d=p.desc[t,n]//u
                    mass*=p.link[t,n]*kernel(d,a,.04)+(1-p.link[t,n])*kernel(d,b,.04)
                for lib in (0,1):
                    offset=bias if lib==0 else 0
                    y=p.calls[t,n,lib]//u
                    if y[0]:
                        mass*=obs(y,a+offset,b+offset,p.decay[t,n,lib],p.dropout[t,n,lib])
                joint[n,e]=mass
        prob+=wt*np.prod(joint.sum(1))
        ev+=wt*joint*joint.sum(1)[::-1,None]
    return prob,ev/prob

for r in [0,4,7,10]:
    raw,_=chromosome(r,1)
    p=SimpleNamespace(**{k:v[:2,:2].copy() if k in
        ('alt','link','desc','decay','dropout','error','valid','calls') else v[:2].copy()
        for k,v in vars(raw).items()})
    p.valid[:]=True
    p.switch[1]=[.17,.11]
    p.depth=p.depth[:,:4]
    states=list(product(range(2),repeat=4))
    likelihood={(t,s):local(p,t,s) for t in range(2) for s in states}
    h=np.zeros((2,2,2))
    b=np.zeros_like(h)
    e=np.zeros((2,2,13))
    total=0.
    for s,v in product(states,repeat=2):
        diff=(np.array(s)!=v).reshape(2,2)
        w=np.where(diff,p.switch[1],1-p.switch[1]).prod()
        w*=likelihood[0,s][0]*likelihood[1,v][0]
        h+=w*np.array([s,v]).reshape(2,2,2)
        b[1]+=w*diff
        e+=w*np.array([likelihood[0,s][1],likelihood[1,v][1]])
        total+=w
    errors=[abs(x/total-y).max().item() for x,y in zip([h,b,e],panel.run(p))]
    print(r,errors)
    assert max(errors)<1e-11
