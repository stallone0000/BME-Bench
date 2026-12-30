import numpy as np
from scipy.optimize import minimize
from dataset.sampler import IPSWeightedSampler


class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        u = embedding/np.linalg.norm(embedding,axis=1,keepdims=True)
        scores = u@u[target]
        scores[target] = -np.inf
        return np.argsort(-scores,kind='stable')[:count]

    @staticmethod
    def compress(blocks, domain, y):
        return Design(blocks,domain,y).search()


class Design:
    def __init__(self, blocks, domain, y):
        self.size = len(domain)
        self.k = k = int(domain.max())
        self.rng = np.random.default_rng(3981)
        self.groups = []
        self.budgets = np.repeat([1,3],k)
        self.mass = []
        data = np.column_stack(blocks)
        self.split = np.cumsum([0]+[b.shape[1] for b in blocks])
        self.slices = [slice(a,b) for a,b in zip(self.split,self.split[1:])]
        centered = np.empty_like(data)
        var = np.zeros(data.shape[1])
        for label in [1,0]:
            for j in range(1,k+1):
                group = domain==j
                idx = np.flatnonzero(group & (y==label))
                budget = 3-2*label
                p = len(idx)/group.sum()
                self.groups.append(idx)
                self.mass.append(p)
                centered[idx] = data[idx]-data[idx].mean(0)
                var += data[idx].var(0,ddof=1)*p*p*(1/budget-1/len(idx))
        # Scale by stratum sampling error and relative importance.
        self.mass = np.array(self.mass)
        self.units = np.array([1.,1.25,.84,.68])
        for unit,s in zip(self.units,self.slices):
            centered[:,s] /= np.sqrt(var[s].sum()+1.e-24)*unit
        self.x = centered
        self.init_w = np.repeat(self.mass/self.budgets,self.budgets)
        self.c = np.repeat(np.eye(k),3,axis=1)
        self.slots = np.repeat(np.arange(2*k),self.budgets)
        self.candidates = np.concatenate([self.groups[g] for g in self.slots])
        self.slot = np.repeat(np.arange(4*k),[len(self.groups[g]) for g in self.slots])

    def seed(self):
        return np.concatenate([self.rng.choice(g,b,replace=False)
                               for g,b in zip(self.groups,self.budgets)])

    def errors(self,r):
        return np.array([np.linalg.norm(r[s]) for s in self.slices])

    def quality(self,r):
        e = self.errors(r)
        return .5*e.mean()+.5*e.max()

    def refine(self,ids,w,balance=False):
        k = self.k
        h = self.x[ids[k:]]
        r0 = self.mass[:k]@self.x[ids[:k]]
        def f(u):
            r = u@h+r0
            if balance:
                norm2 = np.add.reduceat(r*r,self.split[:-1])
                gradient = r*np.repeat(norm2,np.diff(self.split))
                return 1e6*(norm2@norm2),4e6*(h@gradient)
            return 500*(r@r),1000*(h@r)
        opt = minimize(f,w[k:],jac=True,method='SLSQP',bounds=[(.055,.50)]*(3*k),
                       constraints=dict(type='eq',fun=lambda u:self.c@u-self.mass[k:],
                                        jac=lambda u:self.c),
                       options=dict(ftol=1e-12,maxiter=150))
        out = np.r_[self.mass[:k],opt.x] if opt.success else w
        return out

    def result(self,ids,w):
        ans = np.zeros(self.size)
        ans[ids] = w
        return ans

    def moves(self,ids,gram,ridge):
        """Score support exchanges after optimizing all free masses.

        Equality-constrained ridge makes the inverse well defined even when
        many clinical gradients are collinear. Bound excursions are penalized
        in ranking and resolved exactly on shortlisted supports.
        """
        k = self.k
        size = len(ids)
        system = np.zeros((size,size))
        G = gram[ids[:,None],ids]
        system[k:,k:] = G[k:,k:] + ridge*np.eye(3*k)
        system[k:,:k] = self.c.T
        system[:k,k:] = self.c
        inv = np.linalg.inv(system)
        A = inv[k:,k:]
        w = self.init_w.copy()
        w[k:] -= A@(G[k:]@w)
        # Each proposed change is a rank-two modification of the Gram
        # matrix. Compute all reduced costs using the same inverse.
        slot, new = self.slot,self.candidates
        old = ids[slot]
        gradient = gram[new[:,None],ids]-G[slot]
        slope = gradient@w
        norm = gram[new,new]+gram[old,old]-2*gram[new,old]
        adj = gradient[:,k:]@A
        curvature = norm-np.einsum('ij,ij->i',adj,gradient[:,k:])
        link = 1+adj[np.arange(len(slot)),slot-k]*(slot>=k)
        diag = inv.diagonal()[slot]*(slot>=k)
        denom = link**2+curvature*diag
        base = w[slot]
        t = (link*base-diag*slope)/denom
        gain = (curvature*base**2+2*base*slope*link-diag*slope**2)/denom
        multiplier = -(link*slope+curvature*base)/denom
        shifted = w[k:]-t[:,None]*adj
        shifted += (multiplier*(slot>=k))[:,None]*A[slot-k]
        violation = shifted-np.clip(shifted,.055,.50)
        penalty = max(.015,6*ridge)
        gain += penalty*np.einsum('ij,ij->i',violation,violation)
        used = np.zeros(len(gram),bool)
        used[ids] = True
        gain[used[new]] = np.inf
        return gain, w

    def search(self):
        gram = self.x@self.x.T
        shortlist = []
        for restart in range(12):
            ids = self.seed()
            for ridge,steps in [(.003,25),(.00045,16),(.00006,12)]:
                for _ in range(steps):
                    gains,w = self.moves(ids,gram,ridge)
                    excess = w-np.clip(w,.055,.50)
                    current = max(.015,6*ridge)*(excess@excess)
                    i = gains.argmin()
                    if gains[i]>=current-1e-11:
                        break
                    ids[self.slot[i]] = self.candidates[i]
                # Restore the bounds and polish the true four-block residual.
                w = self.refine(ids,self.init_w)
                quality = self.quality(w@self.x[ids])
                shortlist.append((quality,ids.copy(),w))
        best = np.inf
        for _,ids,w in sorted(shortlist,key=lambda entry:entry[0])[:7]:
            weights = self.refine(ids,w,balance=True)
            quality = self.quality(weights@self.x[ids])
            if quality < best:
                answer = self.result(ids,weights)
                best = quality
        return answer
