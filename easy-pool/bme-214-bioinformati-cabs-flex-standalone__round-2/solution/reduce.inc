    def reduce(self, k, base, bias):
        r, t, n, _ = self.trajectory.coordinates.shape
        frames = self.trajectory.coordinates.reshape(-1,n,3)
        membership = np.repeat(np.eye(r), t, axis=0)
        problem = Panel(frames, self.selection, base, bias, membership)
        return problem.solve(k)


from scipy.optimize import brentq


def responses(w, bias, contacts, n):
    # Jacobians act on perturbations tangent to the population simplex.
    p = w / w.sum()
    eye = np.eye(len(p))
    count = contacts.sum(1)
    kernel = np.exp(-(count[:,None]+count-2*contacts@contacts.T)/(.65*n))
    protection = np.exp(-count/n)
    m = np.array([p, p*0])
    jac = np.array([eye, eye*0])

    def conditional(mass, deriv, log_a, dlog):
        for i in range(2):
            total = mass[i].sum()
            dt = deriv[i].sum(0)
            row = mass[i]/total
            J = (deriv[i]-row[:,None]*dt)/total
            J -= (J @ p)[:,None]
            dt = dt - dt @ p
            dlog = dlog - dlog @ p
            if i == 0:
                yield row, J, log_a, dlog, 0
            else:
                yield row, J, total, dt, 1

    for alpha, tau in ((.35,.45), (.48,.90)):
        jump = tau*kernel
        stay = 1-jump@p
        for i,b in enumerate(bias):
            probe = bias[(i+1)%len(bias)]
            tag = -np.expm1(-.8*protection*probe/(1+probe))
            m[1] += tag*m[0]
            m[0] *= 1-tag
            jac[1] += tag[:,None]*jac[0]
            jac[0] *= (1-tag[:,None])
            aff = np.stack((b,3*np.sqrt(b)))
            a = brentq(lambda z: (m/(1+np.exp(-z)/aff)).sum()-alpha, -40.,40.,xtol=1e-14)
            h = 1/(1+np.exp(-a)/aff)
            slope = m*h*(1-h)
            da = -np.einsum('ij,ijk->k',h,jac)/slope.sum()
            bound = m*h
            deriv = h[:,:,None]*jac + slope[:,:,None]*da
            yield from conditional(bound/alpha,deriv/alpha,a,da)
            free = m*(1-h)/(1-alpha)
            dj = (jac-deriv)/(1-alpha)
            # Differentiating the reversible jump includes destination and stay terms.
            influx = free@jump
            m = stay*free + p*influx
            jac = stay[:,None]*dj + p[:,None]*(jump@dj)
            jac += eye*influx[:,:,None]-free[:,:,None]*jump
    yield from conditional(m,jac,0.,p*0)


class Panel:
    def __init__(self, x, contacts, base, bias, membership):
        self.x = x
        self.raw = contacts
        self.c = contacts[:,np.ptp(contacts,axis=0)>0]
        self.b = bias
        self.A = membership
        self.mass = base@membership
        self.targets = []
        self.g = np.eye(len(x))*1e-6
        self.dose = .002**-2 * np.array([1/(2*len(bias)),16/(2*len(bias)+1)])
        for p,J,a,da,kind in responses(base,bias,contacts,len(x[0])):
            d = x - np.einsum('i,ijk->jk',p,x)
            rad = np.linalg.norm(d,axis=2)
            mat = d@d.transpose(0,2,1)
            cov = np.einsum('i,ijk->jk',p,mat)
            v = max(np.trace(cov),1e-16)
            h = p@self.c
            j = max(h@(1-h),1e-16)
            scales = 1/np.array([v*.045**2,v*.035**2,v*v*.05**2,j*.11**2])/(4*len(bias)+2)
            self.targets.append((d,p@rad,cov,h,a,scales))
            unit = np.einsum('i,ijk->jk',p,d/np.maximum(rad[:,:,None],1e-14))
            dr = rad - np.einsum('ijk,jk->ij',d,unit)
            K = np.zeros_like(self.g)
            for s,f in zip(scales,(d,dr,mat,self.c)):
                f = f.reshape(len(x),-1)
                K += s*(f@f.T)
            self.g += J.T@K@J + self.dose[kind]*np.outer(da,da)
        self.g = .5*(self.g+self.g.T)

    def system(self, ids):
        a = self.A[ids]
        m = len(a)
        block = np.block([[self.g[np.ix_(ids,ids)], a],[a.T,np.zeros((a.shape[1],)*2)]])
        inv = np.linalg.inv(block)
        return inv, inv[:,m:]@self.mass

    def thin(self,k):
        ids = np.arange(len(self.x))
        inv,sol = self.system(ids)
        while len(ids)>k:
            m = len(ids)
            piv = inv.diagonal()[:m]
            score = sol[:m]/np.sqrt(np.maximum(piv,1e-16))
            score[self.A[ids]@self.A[ids].sum(0)<2] = np.inf
            i = score.argmin()
            col = inv[:,i]/piv[i]
            sol -= sol[i]*col
            inv -= np.outer(col,inv[i])
            keep = np.arange(len(inv))!=i
            ids, sol, inv = ids[keep[:m]], sol[keep], inv[keep][:,keep]
        return ids

    def exchange(self, ids):
        # Cost of a deletion followed by admission, with each replica mass fixed.
        k = len(ids)
        for _ in range(45):
            inv,sol = self.system(ids)
            w = sol[:k]
            cross = np.column_stack((self.g[:,ids], self.A))
            proj = cross@inv
            schur = self.g.diagonal()-np.sum(proj*cross,axis=1)
            pivot = inv.diagonal()[:k]
            denom = np.maximum(pivot,1e-12)
            z = -(cross@sol)[:,None] + proj[:,:k]*(w/denom)
            h = schur[:,None]+proj[:,:k]**2/denom
            profit = np.maximum(z,0)**2/np.maximum(h,1e-12)-w*w/denom
            profit[:,pivot<1e-12] = -np.inf
            profit[ids] = -np.inf
            if w.min() < 0:
                profit[:,w>=0] = -np.inf
            i,j = np.unravel_index(profit.argmax(),profit.shape)
            if not np.isfinite(profit[i,j]) or (profit[i,j]<1e-10 and w.min()>0):
                break
            ids[j] = i
        w = self.normalize(ids,self.system(ids)[1][:k])
        return w@self.g[np.ix_(ids,ids)]@w, ids, w

    def normalize(self,ids,w):
        w = np.maximum(w,1e-12)
        a = self.A[ids]
        return w*(a@(self.mass/(w@a)))

    def refine(self,ids,w):
        # Projected Gauss-Newton iterations on exact nonlinear fractions.
        a = self.A[ids]
        c = self.c[ids]
        rows = [(d[ids],*rest) for d,*rest in self.targets]
        def step(w):
            value = 0.
            grad = np.zeros_like(w)
            normal = np.eye(len(ids))*1.e-8
            for (p,J,z,dz,kind),(d,r0,cov,h,z0,scale) in zip(responses(w,self.b[:,ids],self.raw[ids],self.x.shape[1]),rows):
                mu = np.einsum('i,ijk->jk',p,d)
                y = d-mu
                r = np.linalg.norm(y,axis=2)
                unit = np.einsum('i,ijk->jk',p,y/np.maximum(r[:,:,None],1e-14))
                mat = y@y.transpose(0,2,1)
                dr = r - np.einsum('ijk,jk->ij',y,unit)
                errors = (mu, p@r-r0, np.einsum('i,ijk->jk',p,mat)-cov, p@c-h)
                value += self.dose[kind]*(z-z0)**2
                grad += self.dose[kind]*(z-z0)*dz
                normal += self.dose[kind]*np.outer(dz,dz)
                for s,e,f in zip(scale,errors,(y,dr,mat,c)):
                    e = e.ravel()
                    f = f.reshape(len(w),-1)
                    value += s*(e@e)
                    grad += s*(J.T@(f@e))
                    normal += s*(J.T@(f@f.T)@J)
            return value,grad,normal
        value,grad,normal = step(w)
        for _ in range(5):
            H = np.block([[normal,a],[a.T,np.zeros((a.shape[1],)*2)]])
            delta = np.linalg.solve(H,np.r_[grad,np.zeros(a.shape[1])])[:len(w)]
            trial = self.normalize(ids,w-delta)
            v,g,m = step(trial)
            if v>=value: break
            w,grad,normal = trial,g,m
            if value-v < 1.e-8: break
            value = v
        return ids,w

    def solve(self,k):
        best,ids,w = self.exchange(self.thin(k))
        rng = np.random.default_rng(1471)
        for i in range(18):
            trial = ids.copy()
            free = np.setdiff1d(np.arange(len(self.x)),ids)
            size = min(k,len(free),3+i%8)
            trial[rng.choice(k,size,replace=False)] = rng.choice(free,size,replace=False)
            if self.A[trial].sum(0).min()==0: continue
            v,s,u = self.exchange(trial)
            if v<best:
                best,ids,w = v,s,u
        return self.refine(ids,w)
