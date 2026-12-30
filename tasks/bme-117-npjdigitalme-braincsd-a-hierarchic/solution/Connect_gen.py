"""Joint robust inversion of the slice readout and the recruitment process."""
import numpy as np
from torch import nn
from scipy.linalg import solve_triangular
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
    mate = s['mate']
    chosen = []
    # Equalize the influence of large and small covariance modes for screening.
    eye = np.eye(len(net))
    project = eye - .20*np.linalg.inv(lib + .20*eye)
    project -= project.mean(axis=0)
    for i,g in enumerate(s['gate']):
        ix = np.flatnonzero(s['block']==i)
        c = s['link'][i]
        d = np.sqrt(1-c*c)
        var = uncertainty[:,ix].mean(1)
        v = (1-c*c)*var+c*c*var[mate]
        # Score the two inverse rotations against the gated second moments.
        x = coef[:,ix]
        data = np.stack([d[:,None]*x-sign*c[:,None]*x[mate] for sign in (1,-1)])
        first, second = [lib*np.sqrt(np.outer(f,f)) for f in (g[net],1-g[net])]
        # Rank candidate pairs by how much of the observations falls
        # within each member's gated spatial subspace.
        empirical = data@data.transpose(0,2,1)
        scores = []
        for f in (g[net],1-g[net]):
            scaled = empirical*np.sqrt(np.outer(f,f))
            scores.append(scaled.reshape(2,-1)@project.reshape(len(lib),-1).T)
        costs = -scores[0][:,:,None]-scores[1][:,None,:]
        costs[:,np.arange(len(lib)),np.arange(len(lib))] = np.inf
        # Compare shortlisted pairs by joint Gaussian evidence, accounting
        # for the uncertainty of the recovered amplitudes.
        best = np.inf
        for k in costs.ravel().argsort()[:16]:
            flip,p,q = np.unravel_index(k,costs.shape)
            if p == q:
                break
            candidate = first[p]+second[q]
            chol = np.linalg.cholesky(candidate+np.diag(v))
            white = solve_triangular(chol,data[flip],lower=True)
            loss = (white**2).sum()+2*len(ix)*np.log(chol.diagonal()).sum()
            if loss < best:
                best, cov, orientation = loss, candidate, 1-2*flip
        R = np.diag(d)
        R[np.arange(len(d)),mate] = orientation*c
        chosen.append(R@cov@R.T)
    return np.array(chosen)


class Inversion:
    def __init__(self,s):
        self.s = s
        self.T, self.V = s['valid'].shape
        self.L = len(s['block'])
        self.H = s['nuisance']
        self.P = self.L + 1 + self.H.shape[1]
        self.G = len(s['decay'])
        self.R = int(s['region'].max())+1
        self.n = self.P*self.V + (self.G+self.R)*self.T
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
        rho = s['storage']
        self.release = np.where(lag>0,(1-rho)*rho**np.maximum(lag-1,0),0.)
        self.region = s['region']
        self.up = np.argsort(s['drain'])
        self.area = (self.region+self.R*t[:,None]).ravel()
        ar = np.eye(self.T)-s['persist']*np.eye(self.T,k=-1)
        self.pressure = (ar.T@ar)/(1-s['persist']**2)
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
        q = p+self.G*self.T
        return x[:p].reshape(self.V,self.P), x[p:q].reshape(self.G,self.T), x[q:].reshape(self.R,self.T)

    def reset(self,x):
        s = self.s
        a,d,p = self.unpack(x)
        v = np.arange(self.V)
        tau = a[:,self.L]+.5*s['span']
        j = np.minimum(np.floor(tau).astype(int),len(self.grid)-2)
        b = self.grid[j,v]
        diff = self.grid[j+1,v]-b
        b += (tau-j)[:,None,None]*diff
        z = a[:,:self.L]
        src = np.einsum('vtl,vl->tv',b,z)
        derivative = np.einsum('vtl,vl->vt',diff,z)
        self.D = np.concatenate([b,derivative[:,:,None]],axis=2)
        # Diverted contrast emerges in a different parcel on later frames.
        local = p.T[:,self.region]
        flow = np.tanh(local)
        self.alpha = s['diversion']+s['swing']*flow
        self.change = s['swing']*(1-flow**2)*src
        src = self.transport(src,self.alpha*src)+s['response']*local
        history = self.history(d).T[:,self.packet]
        atten = np.exp(-s['saturation']*history**2)
        weights = s['mix'].copy()
        transfer = s['slope']*d.T[:,self.packet]
        weights[:,:,0] -= transfer
        weights[:,:,1] += transfer
        self.M = csr_matrix(((weights*atten[:,:,None]).ravel(),self.col,self.ptr),shape=(src.size,src.size))
        self.M.sum_duplicates()
        self.MT = self.M.T.tocsr()
        rows = np.arange(self.T)[:,None]
        self.gradient = atten*s['slope']*(src[rows,s['index'][:,:,1]]-src[rows,s['index'][:,:,0]])
        mixed = (self.M@src.ravel()).reshape(src.shape)
        self.sens = s['sensitivity']-2*s['saturation']*history*mixed
        return mixed + self.H@a[:,self.L+1:].T + history*s['sensitivity']

    def transport(self,u,stored):
        return u-stored+self.release@stored[:,self.up]

    def history(self,d):
        return np.einsum('gij,gj->gi',self.spin,d)

    def forward(self,x):
        a,d,p = self.unpack(x)
        u = np.einsum('vtl,vl->tv',self.D,a[:,:self.L+1])
        dp = p.T[:,self.region]
        u = self.transport(u,self.alpha*u+self.change*dp)+self.s['response']*dp
        return ((self.M@u.ravel()).reshape(u.shape)+self.H@a[:,self.L+1:].T
                + self.gradient*d.T[:,self.packet] + self.sens*self.history(d).T[:,self.packet])

    def group_sum(self,y):
        return np.bincount(self.group,y.ravel()).reshape(self.T,self.G).T

    def adjoint(self,y):
        x = np.empty(self.n)
        a,d,p = self.unpack(x)
        src = (self.MT@y.ravel()).reshape(y.shape)
        downstream = self.release.T@src[:,self.s['drain']]-src
        p[:] = self.area_sum(src*self.s['response']+downstream*self.change)
        src += self.alpha*downstream
        a[:,:self.L+1] = np.einsum('vtl,tv->vl',self.D,src)
        a[:,self.L+1:] = y.T@self.H
        d[:] = self.group_sum(y*self.gradient)+np.einsum('gij,gi->gj',self.spin,self.group_sum(y*self.sens))
        return x

    def area_sum(self,y):
        return np.bincount(self.area,y.ravel()).reshape(self.T,self.R).T

    def prepare(self,w,precision):
        self.precision = precision[self.s['block']]
        self.lag_prior = 12/self.s['span']**2
        w2 = (self.MT.power(2)@w.ravel()).reshape(w.shape).T
        w1 = (self.M.diagonal().reshape(w.shape)*w).T
        drain_w = (self.release**2).T@w2.T[:,self.s['drain']]
        pressure_w = self.area_sum(w2.T*(self.s['response']-self.change)**2+drain_w*self.change**2)
        system = np.broadcast_to(self.pressure,(self.R,self.T,self.T)).copy()
        system[:,np.arange(self.T),np.arange(self.T)] += pressure_w
        self.press_inv = np.linalg.inv(system)
        w2 = w2*(1-self.alpha.T)**2+drain_w.T*self.alpha.T**2
        w1 *= 1-self.alpha.T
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
        a,d,p = self.unpack(z)
        a[:,:self.L] = np.einsum('lij,jl->il',self.precision,a[:,:self.L])
        a[:,self.L] *= self.lag_prior
        p[:] = p@self.pressure
        d[:] = d@self.smooth
        return z

    def precondition(self,x):
        z = x.copy()
        a,d,p = self.unpack(z)
        a[:] = np.einsum('vij,vj->vi',self.inv,a)
        p[:] = np.einsum('rij,rj->ri',self.press_inv,p)
        d[:] = np.einsum('gij,gj->gi',self.pose_inv,d)
        return z

    def update(self,x,residual,w,precision,steps):
        self.prepare(w,precision)
        def matvec(z):
            return self.adjoint(w*self.forward(z))+self.prior(z)
        A = LinearOperator((self.n,self.n),matvec,dtype=float)
        M = LinearOperator(A.shape,self.precondition,dtype=float)
        dx,_ = cg(A,self.adjoint(w*residual)-self.prior(x),M=M,rtol=1e-5,maxiter=steps)
        a,d,p = self.unpack(x)
        x += dx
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
        a,d,p = model.unpack(x)
        base = scan['valid']/scan['sigma']**2
        precision = np.repeat(np.eye(model.V)[None],len(scan['gate']),axis=0)
        # Start with inflated observation variance so that isolated impulses
        # cannot pin a weakly observed event before transit and pose converge.
        schedule = [(8,5),(4,6),(2.4,7),(1.6,8),
                    (1.2,10),(1,12),(1,15),(1,18)]
        for i,(scale,steps) in enumerate(schedule):
            residual = signal-model.reset(x)
            u = residual / (scale*scan['sigma'])
            if i < 6:
                w = base / (scale**2 * (1 + (u/2.5)**2))
            else:
                # Restore full Gaussian efficiency in the ordinary noise core.
                w = base / (1 + (u/5)**8)
            if i==4:
                var = model.inv.diagonal(axis1=1,axis2=2)
                patterns = route(scan,a,var)
                precision = np.linalg.inv(patterns)
            model.update(x,residual,w,precision,steps)
        series = np.einsum('vtl,vl->tv',model.B[model.net],a[:,:model.L])
        return series,(patterns,model.B,model.inv[:,:model.L,:model.L])
