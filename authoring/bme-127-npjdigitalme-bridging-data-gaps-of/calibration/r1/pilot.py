from copy import deepcopy

import numpy as np
import torch
from scipy.linalg import solve
from scipy.optimize import minimize
from torch.nn import functional as F

from dataset.sampler import IPSWeightedSampler


class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        from fractions import Fraction
        rows = [list(map(Fraction, row)) for row in embedding]
        def score(i):
            dot = sum(x*y for x,y in zip(rows[i],rows[target]))
            return -dot*abs(dot)/sum(x*x for x in rows[i])
        return np.array(sorted((i for i in range(len(rows)) if i!=target),
                               key=score)[:count], dtype=np.int64)

    @staticmethod
    def compress(blocks, domain, y):
        return Design(blocks, domain, y).search()


def path(bank, domain, y):
    enc,dec,crit = deepcopy(bank.models)
    demo,x = bank.demo,bank.x
    d,label = torch.from_numpy(domain),torch.from_numpy(y)
    opt = torch.optim.Adam([*enc.parameters(),*dec.parameters()],lr=.009)
    disc = torch.optim.Adam(crit.parameters(),lr=.013)
    for t in range(4):
        a = np.ones(len(y)) if not t else .35+1.3*(((domain-1)>>(t-1))%2)
        yield a, bank if not t else enc.responses(dec,crit,demo,x,label,d)
        if t == 3:
            break
        weight = torch.from_numpy(a/np.bincount(domain)[domain])
        weight /= weight.sum()
        seq = enc.leaky_relu(enc.ts_encoder(x)[0])
        context = enc.demo_encoder(demo).unsqueeze(1).expand_as(seq)
        features = torch.cat([context,seq],2)
        z = features[:,-1]
        logits = enc.predictor(z)
        disc.zero_grad()
        (weight @ F.cross_entropy(crit(z.detach(),logits.detach()),d,reduction='none')).backward()
        disc.step()
        opt.zero_grad()
        rec = (dec(features[:,:-1])-x[:,1:]).square().mean((1,2))
        risk = F.binary_cross_entropy_with_logits(logits[:,0],label,reduction='none')
        confusion = F.cross_entropy(crit(z,logits),d,reduction='none')
        (weight @ (risk+.6*rec-.4*confusion)).backward()
        opt.step()


def fit(gram, start, basis):
    """Eliminate masses, then solve the box dual on its active faces."""
    h = basis @ gram
    inv = solve(h @ basis.T + 1e-11*np.eye(len(basis)),basis,assume_a='pos')
    proj = basis.T @ inv
    w = start - proj @ (gram @ start)
    lo,hi = .055000001,.499999999
    sign = np.zeros(len(start))
    trial = w
    for _ in range(30):
        viol = np.maximum(lo-trial, trial-hi)
        free = sign==0
        if np.max(viol[free],initial=0)>1.e-10:
            # A single active bound per group can be added in parallel.
            which = np.argmax(np.where(free,viol,-1).reshape(-1,3),axis=1)
            idx = 3*np.arange(len(which))+which
            idx = idx[viol[idx]>1.e-10]
            sign[idx] = np.where(trial[idx]<lo,1,-1)
        else:
            if not sign.any() or (mult*sign[active]>=-1.e-10).all():
                return trial
            sign[active[mult*sign[active]<-1.e-10]] = 0
        active = np.flatnonzero(sign)
        if (np.count_nonzero(sign.reshape(-1,3),axis=1)>2).any():
            break
        target = np.where(sign[active]>0,lo,hi)
        if len(active):
            mult = solve(proj[np.ix_(active,active)],target-w[active],assume_a='pos')
            trial = w + proj[:,active] @ mult
        else:
            trial = w

    # Degenerate face changes: solve the bound dual with nonnegative multipliers.
    def dual(v):
        diff = v[0::2]-v[1::2]
        z = proj@diff
        grad = np.column_stack((w+z-lo,hi-w-z)).ravel()
        return v@grad-.5*diff@z,grad
    res = minimize(dual,np.zeros(2*len(w)),jac=True,method='L-BFGS-B',
                   bounds=[(0,None)]*(2*len(w)),options={'ftol':1e-15,'gtol':1e-12})
    trial = w+proj@(res.x[::2]-res.x[1::2])
    for row,base in zip(trial.reshape(-1,3),start.reshape(-1,3)):
        row[:] = np.clip(row,lo,hi)
        for _ in range(3):
            gap = base.sum()-row.sum()
            j = row.argmin() if gap>0 else row.argmax()
            row[j] = np.clip(row[j]+gap,lo,hi)
    return trial


class Design:
    def __init__(self, blocks, domain, y):
        self.n = len(y)
        k = self.k = int(domain.max())
        self.rng = np.random.default_rng(3981)
        self.groups = [np.flatnonzero((domain==j)&(y==b))
                       for b in (1,0) for j in range(1,k+1)]
        budgets = np.repeat([1,3],k)
        sizes = np.array(list(map(len,self.groups)))
        mass = sizes/np.tile(np.bincount(domain)[1:],2)
        self.start = np.repeat(mass/budgets,budgets)
        self.slots = np.repeat(np.arange(2*k),budgets)
        self.candidates = np.concatenate([self.groups[g] for g in self.slots])
        self.slot = np.repeat(np.arange(4*k),sizes[self.slots])
        self.axes = []
        self.units = np.array([1.,1.5,1.,.85])
        for exposure,values in path(blocks,domain,y):
            rows = np.column_stack(values)*exposure[:,None]
            var = np.zeros(rows.shape[1])
            for g,ids in enumerate(self.groups):
                rows[ids] -= rows[ids].mean(0)
                var += rows[ids].var(0,ddof=1)*mass[g]**2*(1/budgets[g]-1/sizes[g])
            self.cuts = np.cumsum([a.shape[1] for a in values])[:-1]
            for unit,v,b in zip(self.units,np.split(var,self.cuts),np.split(rows,self.cuts,1)):
                b /= np.sqrt(1e-24+v.sum())*unit
            self.axes.append(rows)
        self.axes = np.stack(self.axes)
        # Factor the temporal filter once, shared by all four responses.
        vel = np.linalg.inv(np.eye(4)-.65*np.eye(4,k=-1))
        pos = vel.cumsum(0)
        self.metric = (vel.T@vel+.25*pos.T@pos)/4
        self.base = np.kron(np.eye(k),[[1.,0.,-1.],[0.,1.,-1.]])
        self.basis = np.kron(np.eye(4),self.base)
        self.initial = np.tile(self.start[k:],4)

    def seed(self):
        return np.concatenate([self.rng.choice(g,b,replace=False)
                               for g,b in zip(self.groups,np.repeat([1,3],self.k))])

    def polish(self,ids):
        """Minimax on a fixed support via the four-dimensional simplex dual."""
        k = self.k
        grams = []
        for x in np.split(self.axes[:,ids],self.cuts,axis=2):
            z = x[:,k:].reshape(12*k,-1)
            g = (z@z.T)*np.repeat(np.repeat(self.metric,3*k,0),3*k,1)
            offset = self.start[:k]@x[:,:k]
            lin = np.einsum('tij,tj->ti',x[:,k:],self.metric@offset).ravel()
            # Absorb the fixed event contributions using constant total survivor mass.
            c = (self.metric@offset*offset).sum()
            total = self.initial.sum()
            grams.append(g+(lin[:,None]+lin)/total+c/total**2)
        grams = np.array(grams)
        best = np.inf
        def objective(factors):
            nonlocal best,answer
            g = np.einsum('i,ijk->jk',factors,grams)
            w = fit(g,self.initial,self.basis)
            error2 = (grams@w)@w
            quality = error2.max()+.02*error2.sum()
            if quality < best:
                best = quality
                answer = w
            return -1000*(factors@error2),-1000*error2
        answer = None
        minimize(objective,np.ones(4)/4,method='SLSQP',jac=True,
                 bounds=[(.003,1)]*4,constraints=dict(type='eq',fun=lambda v:v.sum()-1,
                 jac=lambda v:np.ones(4)),options=dict(ftol=1.e-7,maxiter=18))
        out = np.zeros((4,self.n))
        out[:,ids[:k]] = self.start[:k]
        out[:,ids[k:]] = answer.reshape(4,-1)
        return best,out

    def move(self,ids,gram,ridge):
        """Screen shared substitutions with four epoch-specific ridge projections."""
        k = self.k
        G = gram[:,ids[:,None],ids]
        H = self.base
        inv = H.T @ np.linalg.inv(H@G[:,k:,k:]@H.T+ridge*(H@H.T)) @ H
        w = np.tile(self.start,(4,1))
        w[:,k:] -= np.einsum('tij,tj->ti',inv,G[:,k:]@self.start)
        slot,new = self.slot,self.candidates
        old = ids[slot]
        grad = gram[:,new[:,None],ids]-G[:,slot]
        slope = grad@w[:,:,None]
        slope = slope[:,:,0]
        norm = gram[:,new,new]+gram[:,old,old]-2*gram[:,new,old]
        adj = grad[:,:,k:]@inv
        curvature = norm-np.einsum('tij,tij->ti',adj,grad[:,:,k:])
        link = 1+adj[:,np.arange(len(slot)),slot-k]*(slot>=k)
        diag = inv.diagonal(axis1=1,axis2=2)[:,slot-k]*(slot>=k)
        denom = link**2+curvature*diag
        base = w[:,slot]
        gain = (curvature*base**2+2*base*slope*link-diag*slope**2)/denom
        cost = gain.sum(0)
        used = np.zeros(self.n,bool)
        used[ids] = True
        cost[used[new]] = np.inf
        shortlist = np.argpartition(cost, min(60,len(cost)-1))[:60]
        t = ((link*base-diag*slope)/denom)[:,shortlist,None]
        mult = (-(link*slope+curvature*base)/denom)[:,shortlist,None]
        ss = slot[shortlist]
        shifted = w[:,None,k:]-t*adj[:,shortlist]+mult*(ss>=k)[None,:,None]*inv[:,ss-k]
        viol = shifted-np.clip(shifted,.055,.5)
        excess = w[:,k:]-np.clip(w[:,k:],.055,.5)
        cost[shortlist] += max(.02,6*ridge)*((viol**2).sum((0,2))-(excess**2).sum())
        j = shortlist[cost[shortlist].argmin()]
        return cost[j],slot[j],new[j]

    def search(self):
        gram = self.axes @ self.axes.transpose(0,2,1)
        best = np.inf
        for _ in range(3):
            ids = self.seed()
            for ridge,steps in [(.004,28),(.0005,20),(.00005,10)]:
                for i in range(steps):
                    gain,slot,idx = self.move(ids,gram,ridge)
                    if gain>=-1e-10:
                        break
                    ids[slot] = idx
            quality,w = self.polish(ids)
            if quality<best:
                best,answer = quality,w
        return answer
