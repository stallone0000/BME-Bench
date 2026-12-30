import torch as t
import numpy as np
from torch import nn
from scipy.optimize import minimize

class Conn_gen(nn.Module):
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(a.T) for a in x])

    def coff(self,signal,scan):
        s={k:t.as_tensor(v) for k,v in scan.items()}
        y=t.as_tensor(signal)
        T,V=y.shape
        B=s['basis']
        L=B.shape[1]
        times=t.arange(T)
        delta=times[:,None]-times[None,:]
        def impulse(a):
            return (delta>=0)*a**delta.clamp(min=0)
        route=(1-s['storage'])*t.roll(impulse(s['storage']),1,0)
        route[0]=0
        spin=impulse(s['decay'][:,None,None])
        inverse=t.argsort(s['drain'])
        h=s['memory'][:,s['network']]
        mask=s['valid']
        pck=s['packet']
        ix=s['index']
        cols=t.arange(V)
        def diff(a,b):
            return t.cat((a[:1],a[1:]-b*a[:-1]))
        shapes=[(L,V),(T,5),(T,5),(V,),(9,V)]
        splits=[int(np.prod(shape)) for shape in shapes]
        precision = None
        def objective(x):
            vec=t.tensor(x,requires_grad=True)
            z,p,d,tau,beta=[a.reshape(shape) for a,shape in zip(vec.split(splits),shapes)]
            delay=s['span']/2+.45*tau
            X=B@z
            pos=(times[:,None]-delay).clamp(0,T-1)
            k=pos.long()
            Z=X[k,cols]+(pos-k)*(X[(k+1).clamp(max=T-1),cols]-X[k,cols])
            F=Z+s['shift']*(t.cat([Z[1:],Z[-1:]])-Z)
            tone=p[:,s['region']]
            diverted=(s['diversion']+s['swing']*tone.tanh())*F
            H=F-diverted+route@diverted[:,inverse]+s['response']*tone
            motion=.35*d
            r=(spin@diff(motion,1).T[:,:,None]).squeeze(-1).T[:,pck]
            q=s['slope']*motion[:,pck]
            sampled=H[times[:,None,None],ix]
            mix=(s['mix']*sampled).sum(2)+q*(sampled[:,:,1]-sampled[:,:,0])
            pred=mix*t.exp(-s['saturation']*r.square())+s['sensitivity']*r+s['nuisance']@beta
            resid=((pred-y)/s['sigma'])[mask]
            loss=5*t.log1p(resid.square()/5).sum()
            innovations=diff(z,h[1:])/(1-h.square()).sqrt()
            penalty=innovations.square().sum() if precision is None else (
                innovations.reshape(12,5,V)@precision * innovations.reshape(12,5,V)).sum()
            prior=penalty+beta.square().sum()
            prior+=diff(p,s['persist']).square().sum()/(1-s['persist']**2)
            prior+=diff(motion,s['ar']).square().sum()/s['sd']**2
            value=.5*(prior+loss)
            value.backward()
            return value.item(),vec.grad.numpy()
        bounds=[(None,None)]*sum(splits[:2])+[(-1/.35,1/.35)]*splits[2]+[(-float(s['span'])/.9,float(s['span'])/.9)]*V+[(None,None)]*splits[-1]
        opt=minimize(objective,np.zeros(sum(splits)),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':160,'maxcor':12})
        z=opt.x[:L*V].reshape(L,V)
        # Feed posterior block moments back into the bounded joint fit.
        from Connect_gen_f import generator
        cov = generator().estimate(scan,z)
        precision = t.as_tensor(np.linalg.inv(cov))
        fit=minimize(objective,opt.x,method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':160,'maxcor':12})
        z=fit.x[:L*V].reshape(L,V)
        return scan['basis']@z,cov
