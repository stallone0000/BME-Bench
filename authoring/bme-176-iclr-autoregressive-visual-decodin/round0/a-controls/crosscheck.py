"""Private direct sensor-level check without the run factorization."""
import numpy as np
from scipy.linalg import block_diag
from scipy.special import softmax
from itertools import product
from inverse import infer
from calibration import instrument,screen
import torch

rng=np.random.default_rng(994)
r,n,c,d,j,t=2,3,3,3,2,265
p=dict(rho=.84,isi=25,scatter=.18,
       initial=np.array([.25,.75]),transition=np.array([[[.65,.35],[.11,.89]]]),
       live=np.array([[True,False,True],[False,True,False]]),
       eeg=rng.normal(size=(r,n,c,t)).astype('f'),gain=rng.uniform(.7,1.3,(r,c)),
       h=.023*rng.normal(size=(d,c,200)),cov=np.eye(c)*.6+.4,
       nuisance=rng.normal(size=(r,4,c,t)))
P,M=infer(p)
idx=np.arange(t)
N=np.kron(p['cov'],p['rho']**abs(idx[:,None]-idx)/(1-p['rho']**2))
layers=[]
data=[]
noise=[]
for run in range(r):
    keep=np.repeat(p['live'][run],t)
    data.append(p['eeg'][run].reshape(n,-1)[:,keep])
    art=p['nuisance'][run].reshape(4,-1)[:,keep]
    noise.append(N[keep][:,keep]+art.T@art)
    patterns=[]
    for pos in range(j):
        signal=np.zeros((d,c,t))
        start=40+pos*p['isi']
        signal[:,:,start:start+200]=p['h']*p['gain'][run,:,None]
        patterns.append(signal.reshape(d,-1)[:,keep].T)
    layers.append(patterns)
x=np.hstack(data).T.astype(float)
loglike=[]
means=[]
for a,b in product(range(j),repeat=2):
    L=np.vstack([layers[0][a],layers[1][b]])
    distr=block_diag(layers[0][1-a],layers[1][1-b])
    jitter=block_diag(layers[0][a],layers[1][b])*p['scatter']
    B=L*np.sqrt(1-p['scatter']**2)
    S=block_diag(*noise)+distr@distr.T+jitter@jitter.T+B@B.T
    rhs=np.linalg.solve(S,x)
    ell=np.log(p['initial'][a]*p['transition'][0,a,b])-.5*(np.linalg.slogdet(S)[1]+(x*rhs).sum(0))
    loglike.append(ell)
    means.append((B.T@rhs).T)
mass=softmax(loglike,axis=0).reshape(j,j,n)
p2=np.stack([mass.sum(1).T,mass.sum(0).T],axis=1)
m2=(mass[...,None]*np.array(means).reshape(j,j,n,d)).sum(1)/mass.sum(1)[...,None]
for x,y in [(P,p2),(M,m2.transpose(1,0,2))]:
    print("direct check max error",np.max(abs(x-y)))
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)

torch.manual_seed(281)
net=instrument()
e=torch.randn(96,8)
image=screen(e)
maps=net.render(e).clamp(-1,1)
print('clean RMS by level',((maps-image[:,None])**2).mean((0,2,3)).sqrt().tolist())
print('permuted RMS',((maps[:,-1]-image.roll(1,0))**2).mean().sqrt().item())
