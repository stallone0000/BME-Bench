    def reduce(self,k,base,bias):
        x = self.trajectory.coordinates.reshape(len(base),-1,3)
        fit = Response(x,self.selection,base,bias)
        gram = fit.linear()
        rng = np.random.default_rng(1471)
        ids = eliminate(gram,k)
        ids,w = exchange(gram,ids)
        best = 1/w.sum()
        # Perturb several members together to escape a single-exchange basin.
        for repeat in range(15):
            trial = ids.copy()
            free = np.setdiff1d(np.arange(len(base)),trial)
            size = min(len(free),k,3+repeat%8)
            trial[rng.choice(k,size,replace=False)] = rng.choice(free,size,replace=False)
            trial,v = exchange(gram,trial)
            if min(v)>1e-8 and 1/v.sum()<best:
                ids,w,best = trial,v,1/v.sum()
        # Compensate for the quadratic recentering absent from the linear covariance model.
        fit.coeff[2] *= 1.08
        return ids,fit.polish(ids,w)[1]


# Inverse characteristic errors, used only to set relative priorities.
SCALE = np.array([.030,.034,.043,.106])


class Response:
    def __init__(self,x,c,base,bias):
        self.bias = bias/(bias@base)[:,None]
        self.states = []
        for ratio in self.bias:
            p = ratio*base
            d = x - np.einsum('i,ijk->jk',p,x)
            radius = np.linalg.norm(d,axis=2)
            cov = np.einsum('i,ijk->jk',p,d@d.transpose(0,2,1))
            self.states.append((d, radius, cov, c-p@c, ratio, p))
        self.coeff = SCALE**(-2)/len(bias)

    def linear(self):
        # Local influence functions at the full ensemble.
        f = self.bias.shape[1]
        gram = np.zeros((f,f))
        for d,r,cov,contact,b,p in self.states:
            t = np.trace(cov)
            direction = np.einsum('i,ijk->jk',p,d/np.maximum(r[:,:,None],1e-14))
            dr = r - p@r - np.einsum('ijk,jk->ij',d,direction)
            dc = d@d.transpose(0,2,1)-cov
            parts = [d,dr,dc,contact]
            norms = [t,t,t*t,-np.sum(contact.min(0)*contact.max(0))]
            for l,a,z in zip(self.coeff,parts,norms):
                feat = b[:,None]*a.reshape(f,-1)
                gram += (l/z)*(feat@feat.T)
        return gram + 1. + np.eye(f)*1e-9

    def polish(self,ids,w):
        from scipy.optimize import minimize
        rows = [(d[ids], p@r, cov, c[ids], b[ids],
                 self.coeff/[np.trace(cov),np.trace(cov),np.trace(cov)**2,
                             -np.sum(c.min(0)*c.max(0))])
                for d,r,cov,c,b,p in self.states]
        def cost(y):
            val = 0.
            grad = np.zeros_like(y)
            for d,r0,cov,c,b,(a,h,l,m) in rows:
                raw = b*y
                q = raw/raw.sum()
                mu = np.einsum('i,ijk->jk',q,d)
                v = d - mu
                r = np.linalg.norm(v,axis=2)
                err = q@r-r0
                unit = np.einsum('i,ijk->jk',q,v/np.maximum(r[:,:,None],1e-14))
                mat = v@v.transpose(0,2,1)
                dc = np.einsum('i,ijk->jk',q,mat) - cov
                cm = q@c
                val += a*np.sum(mu*mu) + h*(err@err) + l*np.sum(dc*dc) + m*(cm@cm)
                g = (np.einsum('ijk,jk->i',v,a*mu-h*err[:,None]*unit)
                     + h*(r@err) + l*np.einsum('ijk,jk->i',mat,dc) + m*(c@cm))
                grad += 2*b*(g-q@g)/raw.sum()
            return val,grad
        res = minimize(cost,np.maximum(w,1e-8)/w.sum(),method='L-BFGS-B',
                       jac=True,bounds=[(1e-10,None)]*len(w),
                       options=dict(maxiter=65,ftol=1e-10))
        return res.fun,res.x/res.x.sum()


def eliminate(g,k):
    # Start dense. Downdate the inverse after each support restriction.
    active = np.arange(len(g))
    inv = np.linalg.inv(g)
    while len(active)>k:
        w = inv.sum(1)
        score = w/np.sqrt(inv.diagonal())
        drop = score.argmin()
        col = inv[:,drop]
        inv -= np.outer(col,col)/col[drop]
        keep = np.arange(len(w))!=drop
        active,inv = active[keep],inv[keep][:,keep]
    return active


def exchange(g,ids):
    # Price every replacement with both populations and active basis relaxed.
    for _ in range(40):
        inv = np.linalg.inv(g[np.ix_(ids,ids)])
        w = inv.sum(1)
        proj = g[:,ids]@inv
        resid = 1.-proj.sum(1)
        schur = g.diagonal()-np.einsum('ij,ij->i',proj,g[:,ids])
        pivot = inv.diagonal()
        z = resid[:,None]+proj*(w/pivot)
        denom = schur[:,None]+proj*proj/pivot
        profit = np.maximum(z,0)**2/np.maximum(denom,1e-12)-w**2/pivot
        profit[ids] = -np.inf
        if min(w) < 0:
            profit[:,w>=0] = -np.inf
        add,drop = np.unravel_index(profit.argmax(),profit.shape)
        if profit[add,drop]<1e-12 and min(w)>0:
            break
        ids[drop] = add
    w = np.linalg.solve(g[np.ix_(ids,ids)],np.ones(len(ids)))
    return ids,np.maximum(w,1e-9)
