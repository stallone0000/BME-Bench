"""Conditional ground truth from derivatives of the panel evidence."""
import torch as th
import numpy as np
from itertools import product

def _edges(batch, atlas):
    D=th.float64
    bits=list(product(range(2),repeat=3))
    b={k:th.from_numpy(v) for k,v in batch.items()}
    N,T,K=b['y'].shape
    R=b['accept'].size(1)
    states=th.cartesian_prod(*([th.arange(22)]*3))
    lag=th.nn.functional.one_hot(states.T%2,2).permute(0,2,1).to(D)
    phase=((states//2)@th.tensor([121,11,1]))
    select=[th.where(((states%2)==th.tensor(v)).all(1))[0] for v in bits]
    w=b['accept'].clone()
    for k,v in enumerate(bits):
        w[:,max(0,R-sum(v)):,:,k]=0
    single=b['step'].reshape(T,3,22,11,2).sum(3)
    joint=[]
    for v in bits:
        a,c,d=[single[:,j,:,v[j]] for j in range(3)]
        joint.append((a[:,:,None,None]*c[:,None,:,None]*d[:,None,None,:]).flatten(1))
    z=th.einsum('trmk,tkx->trmx',w,th.stack(joint,1))
    def block(sl):
        B=len(atlas[sl])
        # Log fugacities are zero at evaluation. Their gradients count state occupancy.
        u=th.zeros((T,3,B,22),dtype=D,requires_grad=True)
        v=th.zeros((T,B,3),dtype=D,requires_grad=True)
        p=b['prior'][sl]
        start=th.einsum('bi,bj,bk,m->bmijk',p[:,0],p[:,1],p[:,2],b['initial'])
        x=th.zeros((B,R,3,22**3),dtype=D)
        x[:,0]=start.flatten(2)
        evidence=0
        abundance=th.from_numpy(np.expm1(atlas[sl]))
        for t in range(T):
            # Keep the two old-activity populations separate until pulse readout.
            a=(x/z[t]).unsqueeze(3)*lag
            a=a.reshape(-1,22,22,22)
            for mat in b['step'][t].flip(0):
                a=(a @ mat).permute(0,3,1,2)
            a=a.reshape(B,R,6,-1)
            mu=b['signal'][t]
            ph=th.einsum('bj,rmnhkj->brmnhk',b['pulse'][sl,t].double(),mu.log())-mu.sum(-1)
            link=(ph-ph.flatten(1).max(1).values[:,None,None,None,None,None]).exp()
            link=link*w[t,:,:,None,None,:]*b['switch'][t,:,:,None,None]
            link=link.permute(0,1,5,3,2,4).reshape(B,R,8,3,6)
            packed=[]
            for k,ind in enumerate(select):
                shift=sum(bits[k])
                if shift>=R:
                    packed.append(th.zeros(B,R,3,1331,dtype=D))
                else:
                    part=link[:,:R-shift,k] @ a[:,:R-shift].index_select(-1,ind)
                    packed.append(th.nn.functional.pad(part,(0,0,0,0,shift,0)))
            pred=th.cat(packed,-1).index_select(-1,th.cat(select).argsort())
            mean=b['background'][t].expand(B,3,11,11,11,K).clone()
            for j in range(3):
                y=abundance[:,j,:,b['panel'][t]]*b['gain'][t]
                shape=[B,1,1,1,1,K]
                shape[2+j]=11
                mean+=b['mix'][t,:,j,None,None,None,None]*y.reshape(shape)
            ll=(mean.log()*b['y'][sl,t,None,None,None,None,:]-mean).sum(-1).flatten(2)
            obs=(ll-ll.flatten(1).amax(1)[:,None,None]).exp().index_select(2,phase)
            meter=b['meter'][sl,t,None]
            ok=((meter<0)|(meter==th.arange(R)))
            psi=sum(u[t,j].index_select(-1,states[:,j]) for j in range(3))
            x=pred*ok[:,:,None,None]*(obs*(v[t,:,:,None]+psi[:,None]).exp())[:,None]
            scale=x.sum((1,2,3))
            evidence=evidence+scale.log()+ph.flatten(1).amax(1)+ll.flatten(1).amax(1)
            x=x/scale[:,None,None,None]
        du,dv=th.autograd.grad(evidence.sum(),(u,v))
        return du.permute(2,0,1,3).reshape(B,T,3,11,2).numpy(),dv.transpose(0,1).numpy(),evidence.detach().numpy()
    return tuple(np.concatenate(arr) for arr in zip(*(block(slice(i,i+2)) for i in range(0,N,2))))


def distribution(batch,atlas):
    from workloads import assignments
    rho=batch['routing']
    ii,jj=np.nonzero(rho)
    x=dict(batch)
    for k in ('prior','meter','y'):
        x[k]=batch[k][ii]
    x['pulse']=batch['pulse'][ii].copy()
    sel=batch['window']==1
    x['pulse'][:,sel]=batch['pulse'][jj][:,sel]
    p,h,z=_edges(x,atlas[ii])
    log_weight=np.full_like(rho,-np.inf)
    log_weight[ii,jj]=z+np.log(rho[ii,jj])
    maps=assignments(rho)
    values=log_weight[np.arange(len(rho)),maps].sum(1)
    mass=np.exp(values-values.max())
    mass/=mass.sum()
    w=np.array([mass[maps[:,i]==j].sum() for i,j in zip(ii,jj)])
    def average(v):
        result=np.zeros((len(rho),*v.shape[1:]))
        np.add.at(result,ii,v*w.reshape(len(ii),*([1]*(v.ndim-1))))
        return result
    return average(p),average(h)
