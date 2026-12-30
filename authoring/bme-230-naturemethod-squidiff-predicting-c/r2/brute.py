"""A two-well assay with literal path and reader-assignment enumeration."""
import sys, itertools
import numpy as np
sys.path.insert(0,'/tests')
sys.path.insert(0,'/workspace')
from regimes import plate
from reference import solve_exact
import engine
m,c=engine.load()
b,x=plate(m,c,654331,'micro',2,3,4,2,0,2)
r=np.random.default_rng(890713)
def prob(shape):
    v=r.uniform(.2,1,shape)
    return v/v.sum(-1,keepdims=True)
b['meter']=np.array([[-1,1,2],[-1,-1,2]])
b['window']=np.array([1,0,1])
b['balance']=np.array([1])
b['flow']=r.uniform(.05,3,b['flow'].shape)
b['reset']=np.array([[.61,.59],[.43,.57]])
b['seal']=r.uniform(.1,.95,(2,2,3))
b['routing']=np.array([[.7,.4],[.6,.8]])
b['accept']=r.uniform(.1,3,(3,3,3,8))
b['signal']=r.uniform(3,8,(3,3,3,3,2,8,2))
b['pulse']=r.poisson(6,(2,3,2))
b['gain'][:]=.25
b['y']=r.poisson(5,(2,3,4))
b['step'][:]=0
b['prior'][:]=0
idx=[4,9]
b['prior'][...,idx]=prob((2,3,2))
b['step'][...,idx]=prob((3,3,22,2))
states=np.array(list(itertools.product(idx,idx,idx,range(3))))
paths=np.indices((24,)*4).reshape(4,-1).T
flags=states[:,:3]%2
draw=flags.sum(1)
symbol=flags@[4,2,1]
def poisson(k,mu):
    return np.prod(np.exp(-mu)*mu**k,axis=-1)

def direct(n,d,e):
    cumulative=draw[paths[:,1:]].cumsum(1)
    good=np.all((b['meter'][n]<0)|(b['meter'][n]==cumulative),axis=1)
    seq=paths[good]
    spend=cumulative[good]
    initial=b['initial'][states[:,3]]*b['prior'][n,np.arange(3),states[:,:3]].prod(1)
    mass=initial[seq[:,0]]
    for t in range(3):
        before=seq[:,t]
        after=seq[:,t+1]
        spent=spend[:,t]-draw[after]
        a=states[before]
        z=states[after]
        mu=b['background'][t]+b['gain'][t]*np.einsum('nc,nck->nk',b['mix'][t,states[:,3]],
            np.expm1(x[n,np.arange(3),states[:,:3]//2])[:,:,b['panel'][t]])
        mass*=poisson(b['y'][n,t],mu)[after]
        for q in range(3):
            for old,s in enumerate(states):
                match=(spent==q)&(before==old)
                m=s[3]
                g=b['accept'][t,q,m,symbol]*(q+draw<=2)*b['switch'][t,m,states[:,3]]
                for c in range(3):
                    g*=b['step'][t,c,s[c],states[:,c]]
                i,j,k=b['order'][t]
                for ch,u in [(i,s[k]),(j,states[:,i]),(k,states[:,j])]:
                    g*=b['flow'][t,ch,u,s[ch],states[:,ch]]
                g/=g.sum()
                rate=b['signal'][t,q,m,states[:,3],s[m]%2,symbol]
                g*=poisson(b['pulse'][(d if t==0 else e) if b['window'][t] else n,t],rate)
                mass[match]*=g[after[match]]
    mass*=b['routing'][n,d]*b['reset'][n,e]*b['seal'][d,e,spend[:,0]]
    return [np.stack([np.bincount(row,weights=mass*(spend[:,0]==q),minlength=24)
                      for row in seq[:,1:].T]) for q in (0,1)]
perms=[]
for left,right in itertools.product(itertools.permutations(range(2)),repeat=2):
    a,h=[direct(n,left[n],right[n]) for n in range(2)]
    for q in range(2):
        u,v=a[q],h[1-q]
        perms.append(np.stack([u*v[0].sum(),v*u[0].sum()]))
p=sum(perms)
p/=p[0,0].sum()
cell=np.stack([p@np.eye(22)[states[:,j]] for j in range(3)],2).reshape(2,3,3,11,2)
cap=p@np.eye(3)[states[:,3]]
sys.path.insert(0,'/workspace')
import engine
_,c=engine.load()
print('joint assignment and volume probabilities',[float(t[0,0].sum()/sum(perms)[0,0].sum()) for t in perms])
for name,(u,v) in [('grader',solve_exact(x,b)),('oracle',c.resolve(x,b))]:
    err=max(np.abs(cell-u).max(),np.abs(cap-v).max())
    print(name,err)
    assert err<1e-10
