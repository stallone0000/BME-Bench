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
        self.units = np.array([.022,.044,.0245,.0192])/.022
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

    def refine(self,ids,w):
        k = self.k
        h = self.x[ids[k:]]
        r0 = self.mass[:k]@self.x[ids[:k]]
        def f(u):
            r = u@h+r0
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

    def search(self):
        k = self.k
        best = np.inf
        for restart in range(16):
            ids = self.seed()
            w = self.init_w.copy()
            for cycle in range(8):
                residual = w@self.x[ids]
                changed = False
                for i in self.rng.permutation(len(w)):
                    avail = self.groups[self.slots[i]]
                    valid = avail[~np.isin(avail,ids,assume_unique=True)]
                    if not len(valid):
                        continue
                    proposal = residual + w[i]*(self.x[valid]-self.x[ids[i]])
                    value = np.einsum('ij,ij->i',proposal,proposal)
                    p = value.argmin()
                    if value[p]+1e-15 < residual@residual:
                        ids[i] = valid[p]
                        residual = proposal[p]
                        changed = True
                w = self.refine(ids,w)
                r = w@self.x[ids]
                score = self.quality(r)
                if score<best:
                    best = score
                    answer = self.result(ids,w)
                if not changed:
                    break
        return answer
