"""Robust packet calibration followed by conditional atlas and transit estimation."""
import numpy as np
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


def profiles(scan):
    # Response to a unit innovation, including all later event carry-over.
    h = scan['memory'].T
    bank = np.tile(scan['basis'], (len(h),1,1))
    for j in range(h.shape[1]-2,-1,-1):
        bank[:,:,j] += h[:,j+1,None]*bank[:,:,j+1]
    return bank*np.sqrt(1-h[:,None,:]**2)


def route(s, coef, uncertainty):
    lib, net = s['library'], s['network']
    chosen = []
    for i,g in enumerate(s['gate']):
        ix = np.flatnonzero(s['block']==i)
        covariance = np.zeros_like(lib[0])
        costs = []
        for fraction in (g[net],1-g[net]):
            # Identify each bank on its dominant networks. Downweight
            # directions poorly constrained by this burst's readout.
            keep = np.flatnonzero(fraction>=.5)
            scale = np.sqrt(fraction[keep])
            C = lib[:,keep][:,:,keep]*np.outer(scale,scale)
            C += np.diag(1-fraction[keep]+uncertainty[keep][:,ix].mean(1))
            x = coef[keep][:,ix]
            costs.append(np.linalg.slogdet(C)[1]*len(ix) +
                         (np.linalg.solve(C,np.broadcast_to(x,(len(C),*x.shape)))*x).sum((1,2)))
        cost = costs[0][:,None]+costs[1]
        np.fill_diagonal(cost,np.inf)
        ids = np.unravel_index(cost.argmin(),cost.shape)
        for k,f in zip(ids,(g[net],1-g[net])):
            covariance += np.sqrt(np.outer(f,f))*lib[k]
        chosen.append(covariance)
    return np.array(chosen)


class Inversion:
    def __init__(self,s):
        self.s = s
        self.T, self.V = s['valid'].shape
        self.L = len(s['block'])
        self.H = s['nuisance']
        self.P = self.L + 1 + self.H.shape[1]
        self.G = len(s['decay'])
        self.n = self.P*self.V + self.G*self.T
        self.packet = s['packet']
        self.net = s['network']
        self.B = profiles(s)
        t = np.arange(self.T)
        self.col = (s['index']+self.V*t[:,None,None]).ravel()
        self.ptr = np.arange(0,len(self.col)+1,3)
        self.group = (self.packet+self.G*t[:,None]).ravel()
        # Causal relaxation response to motion increments, with a zero prehistory.
        lag = t[:,None]-t
        low = np.where(lag<0,0.,s['decay'][:,None,None]**np.maximum(0,lag))
        self.spin = low@(np.eye(self.T)-np.eye(self.T,k=-1))
        diff = (np.eye(self.T)-s['ar']*np.eye(self.T,k=-1))/s['sd']
        self.smooth = diff.T@diff
        # Piecewise-linear transit interpolation between integer lags.
        self.grid = []
        f = s['shift'][:,None,None]
        for delay in range(int(np.ceil(s['span']))+1):
            b = self.B[self.net][:,np.maximum(t-delay,0)]
            self.grid.append(b + f*np.diff(b,axis=1,append=b[:,-1:]))
        self.grid = np.array(self.grid)

    def unpack(self,x):
        p = self.P*self.V
        return x[:p].reshape(self.V,self.P), x[p:].reshape(self.G,self.T)

    def reset(self,x):
        s = self.s
        a,d = self.unpack(x)
        v = np.arange(self.V)
        tau = a[:,self.L]+.5*s['span']
        j = np.minimum(np.floor(tau).astype(int),len(self.grid)-2)
        b = self.grid[j,v]
        diff = self.grid[j+1,v]-b
        self.design = b + (tau-j)[:,None,None]*diff
        z = a[:,:self.L]
        src = np.einsum('vtl,vl->tv',self.design,z)
        derivative = np.einsum('vtl,vl->vt',diff,z)
        self.design = np.concatenate([self.design,derivative[:,:,None]],axis=2)
        self.D = np.ascontiguousarray(self.design)
        weights = s['mix'].copy()
        transfer = s['slope']*d.T[:,self.packet]
        weights[:,:,0] -= transfer
        weights[:,:,1] += transfer
        self.M = csr_matrix((weights.ravel(),self.col,self.ptr),shape=(src.size,src.size))
        self.M.sum_duplicates()
        self.MT = self.M.T.tocsr()
        rows = np.arange(self.T)[:,None]
        self.gradient = s['slope']*(src[rows,s['index'][:,:,1]]-src[rows,s['index'][:,:,0]])
        self.sens = s['sensitivity']
        return ((self.M@src.ravel()).reshape(src.shape) + self.H@a[:,self.L+1:].T
                + self.history(d).T[:,self.packet]*self.sens)

    def history(self,d):
        return np.einsum('gij,gj->gi',self.spin,d)

    def forward(self,x):
        a,d = self.unpack(x)
        u = np.einsum('vtl,vl->tv',self.D,a[:,:self.L+1])
        return ((self.M@u.ravel()).reshape(u.shape)+self.H@a[:,self.L+1:].T
                + self.gradient*d.T[:,self.packet] + self.sens*self.history(d).T[:,self.packet])

    def group_sum(self,y):
        return np.bincount(self.group,y.ravel()).reshape(self.T,self.G).T

    def adjoint(self,y):
        x = np.empty(self.n)
        a,d = self.unpack(x)
        src = (self.MT@y.ravel()).reshape(y.shape)
        a[:,:self.L+1] = np.einsum('vtl,tv->vl',self.D,src)
        a[:,self.L+1:] = y.T@self.H
        d[:] = self.group_sum(y*self.gradient)+np.einsum('gij,gi->gj',self.spin,self.group_sum(y*self.sens))
        return x

    def prepare(self,w,precision):
        self.precision = precision[self.s['block']]
        self.lag_prior = 12/self.s['span']**2
        w2 = (self.MT.power(2)@w.ravel()).reshape(w.shape).T
        w1 = (self.M.diagonal().reshape(w.shape)*w).T
        gram = np.empty((self.V,self.P,self.P))
        l = self.L+1
        D = self.D
        gram[:,:l,:l] = D.transpose(0,2,1)@(w2[:,:,None]*D)
        gram[:,:l,l:] = D.transpose(0,2,1)@(w1[:,:,None]*self.H)
        gram[:,l:,:l] = gram[:,:l,l:].transpose(0,2,1)
        gram[:,l:,l:] = self.H.T@(w.T[:,:,None]*self.H)
        reg = np.ones((self.V,self.P))
        reg[:,:l-1] = self.precision.diagonal(axis1=1,axis2=2).T
        reg[:,l-1] = self.lag_prior
        gram[:,np.arange(self.P),np.arange(self.P)] += reg
        self.inv = np.linalg.inv(gram)
        cross = self.group_sum(w*self.gradient*self.sens)[:,:,None]*self.spin
        normal = self.spin.transpose(0,2,1)@(self.group_sum(w*self.sens**2)[:,:,None]*self.spin)
        normal += self.smooth + cross + cross.transpose(0,2,1)
        normal[:,np.arange(self.T),np.arange(self.T)] += self.group_sum(w*self.gradient**2)
        self.pose_inv = np.linalg.inv(normal)

    def prior(self,x):
        z = x.copy()
        a,d = self.unpack(z)
        a[:,:self.L] = np.einsum('lij,jl->il',self.precision,a[:,:self.L])
        a[:,self.L] *= self.lag_prior
        d[:] = d@self.smooth
        return z

    def precondition(self,x):
        z = x.copy()
        a,d = self.unpack(z)
        a[:] = np.einsum('vij,vj->vi',self.inv,a)
        d[:] = np.einsum('gij,gj->gi',self.pose_inv,d)
        return z

    def navigator(self,x,signal):
        # Robust packet projections remove the shared field transient. The
        # innovation penalty regularizes unobserved frames and slow motion.
        a,d = self.unpack(x)
        self.reset(x)
        y = signal.copy()
        for v in range(self.V):
            mask = self.s['valid'][:,v]
            y[:,v] -= np.median(y[mask,v])
        valid = self.s['valid']
        scale = np.median(np.abs(y[valid]))/.67449
        for _ in range(6):
            resid = y - self.history(d).T[:,self.packet]*self.sens
            w = valid/(scale**2*(1+(resid/(2.25*scale))**2))
            gram = self.spin.transpose(0,2,1)@(self.group_sum(w*self.sens**2)[:,:,None]*self.spin)
            rhs = np.einsum('gij,gi->gj',self.spin,self.group_sum(w*y*self.sens))
            d[:] = np.linalg.solve(gram+self.smooth,rhs[...,None])[...,0].clip(-1,1)
        # Approximate measurement variance from residual uncertainty in
        # the packet fit and in transfer to the neighboring parcel.
        cov = np.linalg.inv(gram+self.smooth)
        transient = np.diagonal(self.spin@cov@self.spin.transpose(0,2,1),axis1=1,axis2=2)
        var = transient.T[:,self.packet]*self.sens**2
        var += 2*self.s['slope']**2*cov.diagonal(axis1=1,axis2=2).T[:,self.packet]
        return np.sqrt(self.s['sigma']**2+var)

    def update(self,x,residual,w,precision,steps):
        self.prepare(w,precision)
        n = self.V*self.P
        def pad(z):
            return np.pad(z,(0,self.n-n))
        def matvec(z):
            u = pad(z)
            return (self.adjoint(w*self.forward(u))+self.prior(u))[:n]
        A = LinearOperator((n,n),matvec,dtype=float)
        M = LinearOperator(A.shape,lambda z: self.precondition(pad(z))[:n],dtype=float)
        dx,_ = cg(A,(self.adjoint(w*residual)-self.prior(x))[:n],M=M,rtol=1e-5,maxiter=steps)
        a,d = self.unpack(x)
        x[:n] += dx
        bound = .5*self.s['span']
        a[:,self.L] = np.clip(a[:,self.L],-bound,bound)
        np.clip(d,-1,1,out=d)


class Conn_gen(nn.Module):
    def batch_corrcoef(self,x):
        z = x-x.mean(axis=1,keepdims=True)
        z /= np.linalg.norm(z,axis=1,keepdims=True)
        return z.transpose(0,2,1)@z

    def coff(self,signal,scan):
        model = Inversion(scan)
        x = np.zeros(model.n)
        a,d = model.unpack(x)
        effective = model.navigator(x,signal)
        base = scan['valid']/effective**2
        precision = np.repeat(np.eye(model.V)[None],len(scan['gate']),axis=0)
        for i,(threshold,steps) in enumerate([(0,18),(9,20),(6,22),(5,26),
                                               (4,32),(3.6,38),(3.5,42),(3.5,46)]):
            residual = signal-model.reset(x)
            w = base if not i else base/(1+(residual/(threshold*effective))**6)
            if i==3:
                var = model.inv.diagonal(axis1=1,axis2=2)
                patterns = route(scan,a,var)
                precision = np.linalg.inv(patterns)
            model.update(x,residual,w,precision,steps)
        series = np.einsum('vtl,vl->tv',model.B[model.net],a[:,:model.L])
        return series,(patterns,model.B,model.inv[:,:model.L,:model.L])
