"""Check prefix Fisher formula by independent, explicit forward perturbation."""
import sys
from types import SimpleNamespace
import numpy as np, torch, bench
from crlb import tangent,assess
from hidden_suite import session
torch.set_num_threads(1)
rng=np.random.default_rng(17107)
S,H,K,M=3,2,11,13
d=rng.normal(size=(S,3))
d/=np.linalg.norm(d,axis=1,keepdims=True)
q=np.linalg.qr(d[...,None],mode="complete")[0][:,:,1:]
w=rng.normal(size=(S,K))
hist=[]
T=np.zeros((H,K))
for i in range(4):
    v=rng.normal(size=(M,M))
    f=SimpleNamespace(covariance=torch.from_numpy(v@v.T+np.eye(M)),
                      stimulus=torch.from_numpy(rng.uniform(.5,1.25,S)),decay=.8)
    A=rng.normal(size=(M,3*S+2*H))
    U=rng.normal(size=(H,K))
    x=(d[:,:,None]*(f.stimulus.numpy()[:,None]*w)[:,None]).reshape(3*S,K)
    hist.append(dict(change=rng.normal(size=(2 if i else 0,*A.shape)),coeff=np.vstack([x,U,T]),
                     Y=np.zeros((M,K)),frame=f,w=w,d=d,ids=np.arange(S),bad=[1,6],U=U,actual=A))
    T=.8*T+U
    def forward(z):
        offset=2*S+S*K
        orient=d+np.einsum('ijk,ik->ij',q,z[:2*S].reshape(S,2))
        orient/=np.linalg.norm(orient,axis=1,keepdims=True)
        drive=w+z[2*S:offset].reshape(S,K)
        state=np.zeros((H,K))
        data=[]
        for p in hist:
            u=p['U']+z[offset:offset+H*K].reshape(H,K)
            offset+=H*K
            count=len(p['change'])
            a=p['actual']+np.einsum('ijk,i->jk',p['change'],z[offset:offset+count])
            offset+=count
            x=(orient[:,:,None]*(drive*p['frame'].stimulus.numpy()[:,None])[:,None]).reshape(3*S,K)
            healthy=np.delete(np.arange(M),p['bad'])
            n=np.linalg.cholesky(p['frame'].covariance.numpy()[np.ix_(healthy,healthy)])
            data.extend(np.linalg.solve(n,(a@np.vstack([x,u,state]))[healthy]).ravel())
            state=p['frame'].decay*state+u
        return np.r_[data,x.ravel(),u.ravel()]
    steps=np.eye(2*S+(S+len(hist)*H)*K+2*i)*1e-5
    jac=np.stack([(forward(z)-forward(-z))/2e-5 for z in steps],axis=1)
    J,L=np.split(jac,[-(3*S+H)*K],axis=0)
    assert np.linalg.matrix_rank(J)==J.shape[1]
    full=(L@np.linalg.pinv(J)).reshape(3*S+H,-1)
    V=full@full.T
    err=np.linalg.norm(V-tangent(hist))/np.linalg.norm(V)
    print('prefix',i+1,J.shape,'relative covariance error',err)
    assert err<1e-8
sys.path.insert(0,'/audit/a-controls/standalone_bypass')
from decode import process
hist=[]
def packets():
    for p in session('contact_dropout',0,bench):
        hist.append(p)
        yield p['frame'],p['pilot'],p['mask'],p['readout'],p['basis'],p['Y'],len(p['ids']),len(p['bad'])
model=bench.sensor(next(session('contact_dropout',0,bench))['seed'])
for x,u in process(model,packets()):
    report=assess(hist,x,u)
    print('standalone direct',len(hist),report['hard'],max(report['ratios'].values()))
    assert report['hard'] and max(report['ratios'].values())<=1.255
