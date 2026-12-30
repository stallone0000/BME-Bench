from copy import deepcopy

import numpy as np
import torch
from scipy.linalg import solve, solve_triangular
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


def fit(gram, start, basis, previous):
    """Primal active set. Each face solves a small Schur complement."""
    h = basis @ gram
    inv = solve(h @ basis.T + 1e-10*np.eye(len(basis)),basis,assume_a='pos')
    proj = basis.T @ inv
    w = start - proj @ (gram @ start)
    lo,hi = .05500001,.49999999
    v = previous.copy()
    sign = (v<lo+1.e-9).astype(int)-(v>hi-1.e-9).astype(int)
    for _ in range(300):
        active = np.flatnonzero(sign)
        trial = w
        if len(active):
            target = np.where(sign[active]>0,lo,hi)
            mult = solve(proj[np.ix_(active,active)],target-w[active],
                         assume_a='pos',check_finite=False)
            trial = w + proj[:,active] @ mult
            trial[active] = target
        outside = ((trial<lo-1.e-10)|(trial>hi+1.e-10))&(sign==0)
        if not outside.any():
            if not len(active) or (mult*sign[active]>=-1.e-10).all():
                return trial
            v = trial
            sign[active[np.argmin(mult*sign[active])]] = 0
        else:
            idx = np.flatnonzero(outside)
            step = (np.where(trial[idx]<lo,lo,hi)-v[idx])/(trial[idx]-v[idx])
            first = np.argmin(step)
            i = idx[first]
            v += np.clip(step[first],0,1)*(trial-v)
            sign[i] = 1 if trial[i]<lo else -1
    return v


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
        self.units = np.array([1.,1.75,1.,1.35])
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
            nonlocal best,answer,previous
            g = np.einsum('i,ijk->jk',factors,grams)
            previous = w = fit(g,self.initial,self.basis,previous)
            error2 = (grams@w)@w
            quality = error2.max()+.02*error2.sum()
            if quality < best:
                best = quality
                answer = w
            return -1000*(factors@error2),-1000*error2
        previous = self.initial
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
        G = np.ascontiguousarray(gram[:,ids[:,None],ids])
        H = self.base
        inv = H.T @ np.linalg.inv(H@G[:,k:,k:]@H.T+ridge*(H@H.T)) @ H
        w = np.tile(self.start,(4,1))
        w[:,k:] -= np.einsum('tij,tj->ti',inv,G[:,k:]@self.start)
        sel = self.rng.choice(len(self.slot),min(450,len(self.slot)),replace=False)
        slot,new = self.slot[sel],self.candidates[sel]
        old = ids[slot]
        grad = np.ascontiguousarray(gram[:,new[:,None],ids]-G[:,slot])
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

    def projected_swaps(self,ids,w,ridge):
        """Rank simultaneous four-column exchanges in the temporal metric."""
        k = self.k
        z = self.axes[:,ids[k:]]
        x = z.reshape(12*k,-1)
        metric = self.metric
        gram = (x@x.T)*np.repeat(np.repeat(metric,3*k,0),3*k,1)
        residual = metric@np.einsum('ti,tij->tj',w[:,ids],self.axes[:,ids])
        # Soften active faces for screening, then restore the box in the refit.
        y = w[:,ids[k:]].ravel()
        margin = np.minimum(y-.055,.5-y)
        gram.flat[::len(gram)+1] += ridge*(1+(.055/(margin+.008))**2)
        h = self.basis
        # Factor the projection as Q.T @ Q. Project each admission once,
        # then reuse it across all three possible survivor substitutions.
        q = solve_triangular(np.linalg.cholesky(h@gram@h.T),h,lower=True)
        p = q.T@q
        used = np.zeros(self.n,bool)
        used[ids] = True
        mask = ~used[self.candidates]
        slot,new = self.slot[mask],self.candidates[mask]
        old = ids[slot]
        # Cross-Gram of each candidate's four deltas against the shared basis.
        cross = (self.axes.reshape(4*self.n,-1)@x.T).reshape(4,self.n,4,3*k)
        cross *= metric[:,None,:,None]
        projected = cross.reshape(4*self.n,12*k) @ q.T
        projected = projected.reshape(4,self.n,-1).transpose(1,0,2)
        diff = projected[new]-projected[old]
        delta = (self.axes[:,new]-self.axes[:,old]).transpose(1,0,2)
        slope = np.einsum('itd,td->it',delta,residual)
        c = (delta@delta.transpose(0,2,1))*metric-diff@diff.transpose(0,2,1)
        idx = (slot-k)[:,None]+3*k*np.arange(4)
        flex = (slot>=k)[:,None,None]
        link = np.eye(4)+flex*(diff@q.T[idx].transpose(0,2,1))
        diag = p[idx[:,:,None],idx[:,None,:]]*flex
        mat = np.empty((len(slot),8,8))
        mat[:,:4,:4],mat[:,:4,4:] = c,link
        mat[:,4:,:4],mat[:,4:,4:] = link.transpose(0,2,1),-diag
        base = w[:,old].T
        sol = np.linalg.solve(mat,np.column_stack((-slope,base))[:,:,None])[:,:,0]
        gain = (sol[:,:4]*slope-sol[:,4:]*base).sum(1)
        for j in np.argsort(gain)[:10]:
            trial = ids.copy()
            trial[slot[j]] = new[j]
            yield trial

    def improve(self,ids,escape=False):
        k = self.k
        def refit(indices,prev):
            z = self.axes[:,indices[k:]].reshape(12*k,-1)
            gram = (z@z.T)*np.repeat(np.repeat(self.metric,3*k,0),3*k,1)
            offset = self.start[:k]@self.axes[:,indices[:k]]
            z = z.reshape(4,3*k,-1)
            lin = np.einsum('tij,tj->ti',z,self.metric@offset).ravel()
            total = self.initial.sum()
            g = gram+(lin[:,None]+lin)/total
            y = fit(g,self.initial,self.basis,prev)
            out = np.zeros((4,self.n))
            out[:,indices[:k]] = self.start[:k]
            out[:,indices[k:]] = y.reshape(4,-1)
            return y@g@y+(self.metric@offset*offset).sum(),out
        score,w = refit(ids,self.initial)
        best,chosen = score,ids
        tabu = set()
        # Allow uphill moves on a stalled support, blocking immediate reversals.
        for it in range(48 if escape else 24):
            prior = w[:,ids[k:]].ravel()
            next_step = None
            ridge = .0001 if escape or it>=10 else .00045
            for trial in self.projected_swaps(ids,w,ridge):
                slot = np.flatnonzero(ids != trial)[0]
                if trial[slot] in tabu:
                    continue
                cost,tape = refit(trial,prior)
                if next_step is None or cost < next_step[0]:
                    next_step = cost,tape,trial,ids[slot]
                if cost < score-1.e-9:
                    break
            if next_step is None or (not escape and next_step[0] >= score-1.e-9):
                break
            score,w,ids,removed = next_step
            if escape:
                tabu.add(removed)
            if score < best:
                best,chosen = score,ids
                if escape: print(it, np.sqrt(self.polish(chosen)[0]/1.08), file=__import__("sys").stderr, flush=True)
        return chosen,self.polish(chosen)

    def search(self):
        gram = self.axes @ self.axes.transpose(0,2,1)
        best = np.inf
        # Stop on a feasible design with a reserve for the suite RMS.
        # Spend additional exchanges on the hardest cohorts only.
        for restart in range(10):
            ids = self.seed()
            for ridge,steps in [(.004,28),(.0005,20),(.00005,10)]:
                for _ in range(steps):
                    gain,slot,idx = self.move(ids,gram,ridge)
                    if gain>=-1e-10:
                        break
                    ids[slot] = idx
            ids,(score,tape) = self.improve(ids)
            if score < best:
                best,answer,incumbent = score,tape,ids
            if best < .098**2 or (restart >= 1 and best < .105**2):
                break
        if best > .091**2:
            _,(score,tape) = self.improve(incumbent,escape=True)
            if score < best:
                answer = tape
        return answer
