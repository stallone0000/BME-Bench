"""Independent small-case likelihood, summing whole phase paths and dense meiosis edges."""
from types import SimpleNamespace
from itertools import product
import numpy as np
from cohort import generate
import panel

def noise(x,m,q):
    d=abs(x-m)
    return .01/64+.99*np.where(d<=2,q**d,0)/(1+2*q+2*q*q)

def emission(p,t,f,states):
    unit=p.unit[t]
    dad,mom=p.parents[t]//unit
    H=states[:,:4].reshape(-1,2,2)
    D=states[:,4:]
    observed=p.alt[t]
    right=(H^p.phase[t]^f)==observed
    marker=np.where(observed==-1,1,np.where(right,1-p.error[t],p.error[t])).prod((1,2))
    tag=p.link[t,p.tracked]
    marker*=np.where(D==0,tag,1-tag).prod(1)
    total=np.zeros(len(states))
    classes=np.zeros((len(states),2,13))
    delta=np.array([-4,-2,-1,1,2,4])
    step=np.zeros((2,13),int)
    step[0,1:7]=step[1,7:]=delta
    mass=p.risk[t]*np.array([.06,.14,.3,.3,.14,.06])
    prior=np.r_[1-p.risk[t],mass*p.father[t],mass*(1-p.father[t])]
    for i,j in product(range(2),repeat=2):
        prob=np.where([i,j],p.orient[t],1-p.orient[t]).prod()
        index=H^f^[i,j]
        for offset,weight in zip([-1,0,1],[p.slip[t]/2,1-p.slip[t],p.slip[t]/2]):
            scores=[]
            for n in range(2):
                x=dad[index[:,n,0],None]+step[0]
                y=mom[index[:,n,1],None]+step[1]
                target=p.probe[t,n]//unit
                a=np.where(x==target,.90,.025)/2+np.where(y==target,.90,.025)/2
                k=p.support[t,n]
                likelihood=prior*a**k*(1-a)**(p.reads[t,n]-k)
                for assay in range(2):
                    u,v=p.calls[t,n,assay]//unit
                    if not u: continue
                    q=p.decay[t,n,assay]
                    drop=p.dropout[t,n,assay]
                    bias=offset if assay==0 else 0
                    dip=np.zeros_like(x,float)
                    for b,c,w in ((x,y,1-drop),(x,x,drop/2),(y,y,drop/2)):
                        for first,second in set(((u,v),(v,u))):
                            dip+=w*noise(first,b+bias,q)*noise(second,c+bias,q)
                    likelihood*=dip
                if p.desc[t,n]:
                    which=list(p.tracked).index(n)
                    likelihood*=noise(p.desc[t,n]//unit,np.where(D[:,which,None]==0,x,y),.04)
                scores.append(likelihood)
            evidence=marker*prob*weight*scores[0].sum(1)*scores[1].sum(1)
            total+=evidence
            for n,score in enumerate(scores):
                classes[:,n]+=evidence[:,None]*score/score.sum(1)[:,None]
    return total,classes/total[:,None,None]

def independent(p):
    T=len(p.unit)
    states=np.array(list(product(range(2),repeat=6)))
    diff=states[:,None]!=states[None,:]
    probs=np.column_stack((np.tile(p.switch,(1,2)),p.relay))
    tr=np.where(diff,probs[:,None,None],1-probs[:,None,None]).prod(3)
    pairs=list(product(range(2),repeat=2))
    table={(t,f):emission(p,t,np.array(f),states) for t in range(T) for f in pairs}
    origins=np.zeros((T,4))
    edges=np.zeros_like(origins)
    events=np.zeros((T,2,13))
    norm=0.
    for path in product(pairs,repeat=T):
        rev=np.array(path)
        wt=np.where(rev^np.vstack(([0,0],rev[:-1])),p.flip,1-p.flip).prod()
        wt*=np.where(p.anchor<0,1,np.where(rev==p.anchor,.955,.045)).prod()
        for t,h in zip(*np.where(p.bridge>=0)):
            wt*=.988 if (rev[t,h]^rev[p.bridge[t,h],h])==p.parity[t,h] else .012
        em,cond=zip(*(table[x] for x in enumerate(path)))
        left=[wt*em[0]]
        for t in range(1,T):
            left.append((left[-1]@tr[t])*em[t])
        norm+=left[-1].sum()
        right=np.ones(len(states))
        for t in reversed(range(T)):
            post=left[t]*right
            origins[t]+=post@states[:,:4]
            events[t]+=np.einsum('i,ijk->jk',post,cond[t])
            if t:
                joint=left[t-1][:,None]*tr[t]*(right*em[t])
                edges[t]+=joint.ravel()@diff[:,:,:4].reshape(-1,4)
                right=tr[t]@(right*em[t])
    events/=norm
    events[~p.valid]=np.eye(13)[0]
    return origins.reshape(T,2,2)/norm,edges.reshape(T,2,2)/norm,events

for name in ['assembly','gaps','overlap','stutter']:
    raw,_=generate(name,6)
    p=SimpleNamespace(**{k:(v if k=='tracked' else v[:4]) for k,v in raw.items()})
    p.bridge[:]=p.parity[:]=-1
    p.bridge[2,0]=0
    p.bridge[3,1]=1
    p.parity[2,0]=1
    p.parity[3,1]=0
    p.bridge[3,0]=2
    p.parity[3,0]=1
    p.anchor[0]=[0,1]
    p.flip[0]=[.07,.6]
    p.depth[2,0]=8
    p.valid[2]=False
    actual=panel.run(p)
    truth=independent(p)
    print(name,[float(abs(a-b).max()) for a,b in zip(actual,truth)])
    for a,b in zip(actual,truth):
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
