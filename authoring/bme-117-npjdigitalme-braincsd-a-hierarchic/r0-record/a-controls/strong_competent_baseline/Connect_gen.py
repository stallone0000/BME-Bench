"""Motion-aware robust atlas reconstruction."""
import numpy as np
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


class AtlasSystem:
    def __init__(self, scan):
        self.scan = scan
        self.B = scan['basis']
        self.H = scan['nuisance']
        self.T, self.V = scan['valid'].shape
        self.L = self.B.shape[1]
        self.n = (self.L+self.H.shape[1])*self.V
        t = np.arange(self.T)
        col = scan['index'] + self.V*t[:,None,None]
        size = self.T*self.V
        self.M = csr_matrix((scan['mix'].ravel(), col.ravel(), np.arange(0,3*size+1,3)),
                            shape=(size,size))
        self.MT = self.M.T.tocsr()
        self.square = self.MT.power(2)
        self.delay = scan['shift']
        self.D = np.diff(self.B,axis=0,append=self.B[-1:])
        self.design = self.B[None] + self.delay[:,None,None]*self.D[None]
        self.rows = [np.flatnonzero(scan['block']==k) for k in np.unique(scan["block"])]

    def predict(self, x):
        z, beta = np.split(x.reshape(-1,self.V), [self.L])
        u = self.B@z + (self.D@z)*self.delay
        return (self.M@u.ravel()).reshape(u.shape) + self.H@beta

    def adjoint(self, y):
        u = (self.MT@y.ravel()).reshape(y.shape)
        return np.vstack([self.B.T@u + (self.D.T@u)*self.delay, self.H.T@y])

    def precondition(self, w, prec):
        # Exact intra-parcel blocks of the weighted normal operator.
        d = self.design
        w2 = (self.square@w.ravel()).reshape(w.shape).T
        w1 = (self.M.diagonal().reshape(w.shape)*w).T
        p = self.n//self.V
        gram = np.zeros((self.V,p,p))
        l = self.L
        gram[:,:l,:l] = d.transpose(0,2,1)@(w2[:,:,None]*d)
        gram[:,:l,l:] = d.transpose(0,2,1)@(w1[:,:,None]*self.H)
        gram[:,l:,:l] = gram[:,:l,l:].transpose(0,2,1)
        gram[:,l:,l:] = self.H.T@(w.T[:,:,None]*self.H)
        reg = np.ones((self.V,p))
        for ix, q in zip(self.rows,prec):
            reg[:,ix] = q.diagonal()[:,None]
        gram[:,np.arange(p),np.arange(p)] += reg
        inv = np.linalg.inv(gram)
        def apply(x):
            return np.einsum('vij,jv->iv',inv,x.reshape(p,-1)).ravel()
        return LinearOperator((self.n,self.n),matvec=apply,dtype=float), inv

    def fit(self, y, w, prec, init, limit):
        def normal(v):
            x = v.reshape(-1,self.V)
            z = self.adjoint(w*self.predict(x))
            for ix,q in zip(self.rows,prec):
                z[ix] += x[ix]@q
            z[self.L:] += x[self.L:]
            return z.ravel()
        A = LinearOperator((self.n,self.n),matvec=normal,dtype=float)
        pre, inv = self.precondition(w,prec)
        v, _ = cg(A,self.adjoint(w*y).ravel(),M=pre,x0=init,
                  rtol=2.e-6,atol=0.,maxiter=limit)
        return v, inv[:,:self.L,:self.L]


def identify(system, v, library):
    # Empirical Bayes, fitting mixture weights to the sample covariance
    # of each reporting interval. Shrink towards the population mean.
    from scipy.optimize import nnls
    estimates = []
    for window in np.array_split(np.arange(system.L),5):
        z = v.reshape(-1,system.V)[window]
        cov = z.T@z
        weights, _ = nnls(library.reshape(len(library),-1).T,cov.ravel())
        weights = weights/max(1.e-9,weights.sum())
        estimates.append(.92*np.einsum("k,kij->ij",weights,library)+.08*library.mean(0))
    return np.array([estimates[min(4,int(ix.mean()*5/system.L))] for ix in system.rows])


class Conn_gen(nn.Module):
    def batch_corrcoef(self, x):
        x_centered = x - x.mean(axis=1,keepdims=True)
        x_normalized = x_centered/np.linalg.norm(x_centered,axis=1,keepdims=True)
        return x_normalized.transpose(0,2,1)@x_normalized

    def coff(self, signal, scan):
        system = AtlasSystem(scan)
        sigma = scan['sigma']
        base = scan['valid']/sigma**2
        library = scan['library']
        population = np.repeat(library.mean(axis=0)[None],len(system.rows),axis=0)
        precision = np.linalg.inv(population)
        w = base
        v = None
        for step, (cutoff, iterations) in enumerate([(6.,24),(4.,24),(3.,28),(2.8,32),(2.8,38)]):
            v, var = system.fit(signal,w,precision,v,iterations)
            residual = (signal-system.predict(v))/sigma
            if step == 1:
                population = identify(system,v,library)
                precision = np.linalg.inv(population)
            w = base/(1.+(residual/cutoff)**4)
        series = system.B@v.reshape(-1,system.V)[:system.L]
        return series, (population,var)
