    def fit(self, case, nominal, ecg):
        model = Problem(case, nominal, ecg)
        x = model.estimate()
        d,r = model.maps(x)
        d = d.clip(150,400)
        return d, np.clip(r,0,np.minimum(100,450-d))


class Problem:
    def __init__(self, c, nominal, ecg):
        self.base = np.stack((nominal,c['reserve']))
        self.basis = c['basis']
        self.level = c['level'][:4,None]
        self.rho = c['rho']
        inv = np.linalg.inv(c['mix'])
        self.W = (inv @ ecg.kernels(c))
        self.s = c['sigma'][:,:,None]
        self.y = (inv @ c['observed']) / self.s
        self.time = c['time']
        self.age = (c['time'][:,None] - c['lat'][:4,None,:]).clip(0,599)
        self.table = c['table']
        self.diff = np.diff(self.table,axis=0)/3.
        self.k = self.basis.shape[1]

    def maps(self,x):
        return self.base + x.reshape(2,-1) @ self.basis.T

    def linearize(self,x,active):
        d,r = self.maps(x)
        u = ((d+self.level*r-150)/3).clip(0,100)[:,None,:]
        i = np.minimum(u.astype(int),99)
        slope = self.diff[i,self.age]
        v = self.table[i,self.age]+(3*(u-i))*slope
        f = np.einsum('tln,btn->blt',self.W,v)/self.s
        # Differentiate only active spatial modes, sharing columns between
        # baseline and challenge sensitivities.
        local = (self.W[None]*slope[:,:,None,:]).reshape(-1,len(d))
        a = (local @ self.basis[:,active]).reshape(4,len(self.time),8,-1)
        a = a.transpose(0,2,1,3)/self.s[:,:,:,None]
        a = np.concatenate((a,a*self.level[:,:,None,None]),axis=-1)
        err = self.y-f
        # Fit the unknown per-channel offset in the innovation domain.
        err[:,:,1:] -= self.rho*err[:,:,:-1]
        a[:,:,1:] -= self.rho*a[:,:,:-1]
        q = np.full(len(self.time),1.-self.rho)
        q[0] = 1.
        return err.reshape(32,-1),a.reshape(32,len(q),-1),q

    def normal(self,x,active,width,redescend):
        err,A,q = self.linearize(x,active)
        b = np.median(err,axis=1)/(1.-self.rho)
        for _ in range(5):
            residual = err-b[:,None]*q
            z = abs(residual)/width
            if redescend:
                w = .003+.997/(1+np.exp(np.minimum(40.,.498*residual**2-4.3)))
            else:
                w = 1/np.maximum(1,z)
            wq = w*q
            div = wq @ q
            b = (wq*err).sum(1)/div
        rhs = (w*(err-b[:,None]*q)).ravel()
        proj = np.einsum('bt,btj->bj',wq,A)
        J = A.reshape(len(rhs),-1)
        H = (J.T*w.ravel())@J - (proj.T/div)@proj
        return H,J.T@rhs

    def estimate(self):
        x = np.zeros(2*self.k)
        active = np.arange(self.k)
        for it,width in enumerate([10,5,3,2,2,2,2,2,2]+[4]*14):
            idx = np.r_[active,self.k+active]
            H,g = self.normal(x,active,width,it>=9)
            reg = np.where(active<5,1./4**2,1./7**2)
            reg = np.r_[reg,reg*1.6]
            center = np.zeros(len(idx))
            if it>14:
                amp = np.r_[np.where(active<5,0.,22.),np.where(active<5,0.,17.)]
                center = amp*np.sign(x[idx])
                reg = np.where(amp>0,1/(0.19*amp+1.e-6)**2,reg)
            H.flat[::len(idx)+1] += reg
            y = np.linalg.solve(H,g-reg*(x[idx]-center))+x[idx]
            if it==14:
                # Eliminate paired modes by the increase in the local
                # quadratic objective after reoptimizing all other modes.
                keep = list(active)
                cov = np.linalg.inv(H)
                while len(keep)>9:
                    n = len(keep)
                    j = np.arange(5,n)
                    mat = np.stack((j,j+n),axis=1)
                    block = cov[mat[:,:,None],mat[:,None,:]]
                    delta = np.linalg.solve(block,y[mat,None])
                    cost = (y[mat]*delta[:,:,0]).sum(1)
                    loc = np.argmin(cost)
                    pair = mat[loc]
                    keep.pop(pair[0])
                    rest = np.delete(np.arange(2*n),pair)
                    U = cov[rest][:,pair]
                    y = y[rest] - (U@delta[loc])[:,0]
                    cov = cov[np.ix_(rest,rest)] - U@np.linalg.solve(block[loc],U.T)
                # Reconsider neighbours in support space with the same
                # profiled Hessian. Correlated nearby patches can trade
                # places when a pair is eliminated too early.
                target = g+H@x[idx]
                for _ in range(3):
                    sets = np.tile(keep,(1+4*(self.k-9),1))
                    avail = np.setdiff1d(active,keep)
                    for j in range(4):
                        sets[1+j*len(avail):1+(j+1)*len(avail),j+5] = avail
                    choices = np.hstack((sets,sets+self.k))
                    mat = H[choices[:,:,None],choices[:,None,:]]
                    rhs = target[choices]
                    sol = np.linalg.solve(mat,rhs[:,:,None])[:,:,0]
                    cost = -(rhs*sol).sum(1)
                    mismatch = np.abs(sol.reshape(len(sol),2,9)[:,:,5:]) / np.array([22.,17.])[:,None] - 1.
                    cost += 12.*(mismatch**2).sum((1,2))
                    best = np.argmin(cost)
                    keep = sets[best]
                    y = sol[best]
                    if best==0:
                        break
                active = np.array(keep)
                idx = np.r_[active,self.k+active]
            x[:] = 0.
            x[idx] = y
        return x
