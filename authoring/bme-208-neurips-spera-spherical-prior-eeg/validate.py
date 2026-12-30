"""Check the fast inference operators against unrelated dense factorizations."""
import numpy as np
from scipy.special import softmax
from eeg.inference import identify, trajectory
from eeg.views import instrument, encode_teacher_targets, compute_logspec_view
from phantom import generate
import torch
r,G,X,_=generate(3,1,600542)
H=(r['leads']@np.column_stack((G,r['ocular'])))*r['amp'][:,None]
offset, contacts, timing, faults = identify(r,H)
M,L = r['y'].shape[1:]
cut=M//2
g=int(r['gap'][0])
p,sd,rho=r['fault']
a=r['decay']; theta=np.pi*r['freq']/100
def mode_cov(lag):
    return a**lag[...,None]*np.cos(lag[...,None]*theta)

def observation(b,d):
    i,j=np.nonzero(np.arange(L)[None,:]<np.where(np.arange(M)<cut,L,L-g)[:,None])
    t=j+d*(i>=cut)
    return i,t,r['y'][b,i,j]

b=0
idx=np.flatnonzero(np.any(r['leads'][b],axis=0))
ll=[]
for f in [*idx,-1]:
    prob=p/len(idx) if f>=0 else 1-p
    row=[]
    for d in range(g+1):
        i,t,y=observation(b,d)
        lag=np.abs(t[:,None]-t)
        cov=np.einsum('ijk,ik,jk->ij',mode_cov(lag),H[b,i],H[b,i])
        cov+=np.diag(r['sigma'][b,i]**2)
        if f>=0:
            u=r['leads'][b,i,f]
            cov+=np.outer(u,u)*sd**2*rho**lag
        row.append(np.log(prob)-.5*(np.linalg.slogdet(cov)[1]+y@np.linalg.solve(cov,y)))
    ll.append(row)
joint=softmax(np.array(ll),axis=None)
err=max(np.max(abs(joint.sum(0)-timing[0])),np.max(abs(joint.sum(1)-faults[0,np.r_[idx,-1]])))
print('packet marginal max difference',err)
assert err<1.e-9
# Conditional Gaussian mean over two adjacent gates, including an amplitude step.
R=dict(r)
for k in ('sigma','y','leads','amp'):
    R[k]=r[k][:2]
s=trajectory(R,H[:2],offset[:2],contacts[:2],4).mean(-1)
obs=[observation(b,offset[b]) for b in range(2)]
i,t,y=map(np.concatenate,zip(*obs))
b=np.repeat(np.arange(2),len(y)//2)
t+=b*L
lag=np.abs(t[:,None]-t)
J=H[b,i]
u=contacts[b,i]
S=np.einsum('ijk,ik,jk->ij',mode_cov(lag),J,J)+np.diag(r['sigma'][b,i]**2)
S+=np.outer(u,u)*sd**2*rho**lag*(b[:,None]==b)
cross=mode_cov(np.abs(np.arange(2*L)[:,None]-t))*J[None]
truth=np.einsum('ijk,j->ik',cross,np.linalg.solve(S,y))
print('two-gate posterior mean max difference',abs(truth-s).max())
assert abs(truth-s).max()<1.e-9
# Trace real forwards, including both attention forms.
net=instrument()
calls=[]
for name, op in net.named_modules():
    if name in ['spatial_bias','spatial_qk_feat','coord_embed'] or name.startswith('blocks.') and name.count('.')==1:
        op.register_forward_hook(lambda module, args, out, key=name: calls.append(key))
ct,pt=[torch.from_numpy(t)[None] for t in np.where(r['target'])]
z,x=encode_teacher_targets(net,torch.tensor(X).float()[None],torch.tensor(r['xyz']).float()[None],ct,pt,torch.zeros_like(ct,dtype=torch.bool))
spectral=compute_logspec_view(x[0],200)
print('probe',calls, 'features',list(z.shape),'spectra',list(spectral.shape))
assert len(calls)==7 and spectral.shape[-1]==45 and z.shape[-1]==48
