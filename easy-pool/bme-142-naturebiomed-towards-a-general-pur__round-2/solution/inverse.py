"""Causal multi-echo estimator. The posterior includes the spin reservoir,
shared calibration and a finite history of the correlated residuals."""
import numpy as np
from numba import njit
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.sparse import csr_matrix


@njit(cache=True)
def sources(idx, loc, pair, shape, maps, field, grad, motion_map, echo, pe,
            split, timing, x, spin, ds, mix, coil, receiver, derivatives):
    """Two sources per retained voxel. Differentiate before intensity mixing."""
    k = maps.shape[1]-1
    r = field.shape[1]
    prev = k+3+r
    first = prev+k
    leak = first+len(spin)+1
    width = leak+1+len(receiver)
    w = shape[2]
    d = x[k:k+3]
    psi = motion_map @ d + x[k+3:prev]
    out = np.empty(len(idx))
    jac = np.zeros((len(idx), width if derivatives else 0))
    lo = np.empty(3, np.int64)
    frac = np.empty(3)
    inside = np.empty(3)
    g = np.empty(3)
    tmp = np.empty((2,leak))
    mag = np.empty(2)
    a = np.empty(k+1)
    b = np.empty(k+1)
    a[0] = b[0] = 1.
    for j in range(k):
        scale = echo if j < split else 1.
        a[1+j] = x[j]*scale
        b[1+j] = x[prev+j]*scale
    now = maps @ a
    old = maps @ b
    prob = 1/(1+np.exp(-mix))
    lam = .35*prob
    for row,v in enumerate(idx):
        for side in range(2):
            u = v if side==0 else pair[v]
            z = u % w
            lead = timing[z]
            shift = 0.
            det = 1.
            for j in range(r):
                shift += pe*field[u,j]*psi[j]
                det += pe*grad[u,j]*psi[j]
            for j in range(3):
                pos = loc[u,j]+d[j]+(shift if j==1 else 0.)
                stop = shape[j]-1
                inside[j] = 1. if 0. <= pos <= stop else 0.
                pos = max(0., min(pos, stop))
                lo[j] = min(int(pos),stop-1)
                frac[j] = pos-lo[j]
            val = spin[z]
            if derivatives:
                tmp[side,:] = 0.
                g[:] = 0.
            for i in range(2):
                wx = frac[0] if i else 1.-frac[0]
                for j in range(2):
                    wy = frac[1] if j else 1.-frac[1]
                    for l in range(2):
                        wz = frac[2] if l else 1.-frac[2]
                        q = ((lo[0]+i)*shape[1]+lo[1]+j)*w+lo[2]+l
                        weight = wx*wy*wz
                        f = (1.-lead)*now[q]+lead*old[q]
                        val += weight*f
                        if derivatives:
                            for m in range(k):
                                tmp[side,m] += weight*maps[q,m+1]
                            g[0] += (2*i-1)*wy*wz*f
                            g[1] += (2*j-1)*wx*wz*f
                            g[2] += (2*l-1)*wx*wy*f
            mag[side] = det*np.exp(.01*val)
            if derivatives:
                for m in range(k):
                    f = tmp[side,m]*(echo if m<split else 1.)
                    tmp[side,m] = f*(1.-lead)
                    tmp[side,prev+m] = f*lead
                for j in range(3):
                    tmp[side,k+j] = g[j]*inside[j]
                for j in range(r):
                    f = pe*(g[1]*inside[1]*field[u,j]+100.*grad[u,j]/det)
                    tmp[side,k+3+j] = f
                    for l in range(3):
                        tmp[side,k+l] += f*motion_map[j,l]
                tmp[side,k+2] += ds[z,0]
                tmp[side,first:leak] = ds[z,1:]
        total = (1.-lam)*mag[0]+lam*mag[1]
        out[row] = 100.*np.log(total)-maps[v,0]
        if derivatives:
            share = lam*mag[1]/total
            for j in range(leak):
                jac[row,j] = tmp[0,j]*(1-share)+tmp[1,j]*share
            jac[row,leak] = 55.*lam*(1-prob)*(mag[1]-mag[0])/total
        for j in range(len(receiver)):
            out[row] += coil[v,j]*receiver[j]
            if derivatives:
                jac[row,leak+1+j] = coil[v,j]
    return out,jac


@njit(cache=True)
def pulse(flip, m, decay, m0, dz, rf):
    """Scanner excitation to tissue, relaxation, and tissue to scanner.
    Derivative columns are through-plane displacement, reservoir and RF gain."""
    w = len(m)
    angle = np.empty(w)
    da = np.empty((w,w+2))
    da[:] = 0.
    gain = 1+.12*np.tanh(rf)
    for i in range(w):
        u = i-dz
        lo = max(0,min(int(u),w-2))
        f = min(1.,max(0.,u-lo))
        a = (1.-f)*flip[lo]+f*flip[lo+1]
        angle[i] = gain*a
        if 0 < u < w-1:
            da[i,0] = gain*(flip[lo]-flip[lo+1])
        da[i,-1] = a*.12*(1-np.tanh(rf)**2)
    s,c = np.sin(angle),np.cos(angle)
    contrast = 100*np.log(m*s/(m0*np.sin(.85)))
    new = 1.-decay+decay*m*c
    dc = (100*c/s).reshape(w,1)*da
    dn = (-decay*m*s).reshape(w,1)*da
    for i in range(w):
        dc[i,i+1] = 100./m[i]
        dn[i,i+1] = decay[i]*c[i]
    spin = np.empty(w)
    ds = np.empty_like(dc)
    for i in range(w):
        u = i+dz
        lo = max(0,min(int(u),w-2))
        f = min(1.,max(0.,u-lo))
        spin[i] = (1.-f)*contrast[lo]+f*contrast[lo+1]
        ds[i] = (1.-f)*dc[lo]+f*dc[lo+1]
        if 0 < u < w-1:
            ds[i,0] += contrast[lo+1]-contrast[lo]
    return spin,ds,new,dn


class Filter:
    def __init__(self, p):
        self.p = p
        self.shape = p['anat'].shape
        d,h,w = self.shape
        self.k,_,q = p['design'].shape
        k = self.k
        self.r = len(p['b0_amp'])
        self.j = len(p['coil'])
        self.u = len(p['rf'])
        self.n = n = k+self.r
        self.split = int(p['split'])
        self.loc = np.indices(self.shape).reshape(3,-1).T.copy()
        self.pair = np.roll(np.arange(d*h*w).reshape(self.shape),(h//2,w//2),(1,2)).ravel()
        def flat(a):
            return a.reshape(len(a),-1).T.copy()
        self.maps = np.column_stack((p['anat'].ravel(),flat(p['maps'])))
        self.field = flat(p['b0_basis'])
        self.grad = flat(np.gradient(p['b0_basis'],axis=2))
        self.coil = flat(p['coil'])
        self.decay = np.exp(-float(p['tr'])/p['t1'])
        self.m0 = (1-self.decay)/(1-self.decay*np.cos(.85))
        # Latent register. The residual process uses a finite conditional GP.
        self.order = 7
        self.d = n*self.order
        self.m = self.d+3
        self.prev = self.m+w
        self.design = self.prev+k
        self.g = self.design+k*q
        self.nav = self.g+3*self.j*len(p['drift'])
        self.rf = self.nav+3*self.u
        self.h = self.rf+self.u
        self.size = self.h+3
        self.mean = np.zeros(self.size)
        self.mean[self.m:self.prev] = self.m0
        self.cov = np.eye(self.size)
        self.cov[:self.design,:self.design] = 0.
        self.cov[self.d:self.m,self.d:self.m] = np.eye(3)*.65**2
        self.sd = np.r_[p['amp'],p['b0_amp']]
        tau = np.r_[p['tau'],p['b0_tau']]
        dt = np.subtract.outer(np.arange(self.order+1),np.arange(self.order+1))*float(p['tr'])
        self.kernel = np.exp(-.5*(dt[None]/tau[:,None,None])**2)+1e-4*np.eye(len(dt))
        self.transitions = {}
        # Local measurement coordinates (functional, pose, B0, previous
        # functional, spin, transmit, leakage, receiver, navigator bias).
        self.xprev = n+3
        self.xm = self.xprev+k
        self.xrf = self.xm+w
        self.xh = self.xrf+1
        self.xg = self.xh+3
        self.xnav = self.xg+3*self.j
        self.width = self.xnav+3
        self.cols = [np.r_[:self.xh,self.xh+e,self.xg+e*self.j+np.arange(self.j)] for e in range(3)]
        self.spin_cols = np.r_[k+2,self.xm:self.xh]

    def predict(self,t):
        length = min(t,self.order)
        n = self.n
        if length not in self.transitions:
            mat = np.zeros((n,self.d))
            variance = self.kernel[:,0,0].copy()
            if length:
                C = self.kernel[:,:length+1,:length+1]
                coeff = np.linalg.solve(C[:,1:,1:],C[:,1:,0:1])[:,:,0]
                mat[np.arange(n)[:,None],np.arange(n)[:,None]+n*np.arange(length)] = coeff
                variance -= (coeff*C[:,1:,0]).sum(1)
            self.transitions[length] = mat,variance*self.sd**2
        mat,variance = self.transitions[length]
        cross = mat@self.cov[:self.d]
        block = cross[:,:self.d]@mat.T+np.diag(variance)
        end = self.d
        forecast = mat@self.mean[:end]
        self.mean[n:end] = self.mean[:end-n].copy()
        self.mean[:n] = forecast
        self.cov[n:end,n:end] = self.cov[:end-n,:end-n].copy()
        self.cov[n:end,end:] = self.cov[:end-n,end:].copy()
        self.cov[end:,n:end] = self.cov[n:end,end:].T
        self.cov[:n,:n] = block
        self.cov[:n,n:end] = cross[:,:end-n]
        self.cov[:n,end:] = cross[:,end:]
        self.cov[n:,:n] = self.cov[:n,n:].T
        if t:
            self.cov[self.d:self.m,self.d:self.m] += np.eye(3)*.28**2

    def project(self,t):
        p,k = self.p,self.k
        A = np.zeros((self.width,self.size))
        A[:k,:k] = np.eye(k)
        A[k:k+3,self.d:self.m] = np.eye(3)
        A[k+3:self.xprev,k:self.n] = np.eye(self.r)
        A[self.xprev:self.xm,self.prev:self.design] = np.eye(k)
        A[self.xm:self.xrf,self.m:self.prev] = np.eye(len(self.m0))
        A[self.xrf,self.rf:self.h] = p['rf'][:,t]
        A[self.xh:self.xg,self.h:] = np.eye(3)
        def blocks(i,j,count,weights):
            size = weights.shape[-1]
            ix = np.arange(count)[:,None]
            A[i+ix,j+ix*size+np.arange(size)] = weights
        blocks(0,self.design,k,p['design'][:,t])
        blocks(self.xg,self.g,3*self.j,p['drift'][:,t])
        blocks(self.xnav,self.nav,3,p['nav_drift'][:,t])
        return csr_matrix(A)

    def reservoir(self,x):
        return pulse(self.flip,x[self.xm:self.xrf],self.decay,self.m0,x[self.k+2],x[self.xrf])

    def read(self,e,idx,x,spin,ds,derivatives):
        j = self.xg+e*self.j
        return sources(idx,self.loc,self.pair,self.shape,self.maps,self.field,self.grad,
                       self.p['b0_motion'],self.p['te'][e]/30,self.p['pe_scale'][e],
                       self.split,self.timing,x,spin,ds,self.mix[e]+.55*x[self.xh+e],
                       self.coil,x[j:j+self.j],derivatives)

    def feasible(self,x):
        if np.any(x[self.xm:self.xrf] <= .1) or np.any(x[self.xm:self.xrf] > 1.00001):
            return False
        psi = self.p['b0_motion']@x[self.k:self.k+3]+x[self.k+3:self.xprev]
        shift = self.grad@psi
        pe = self.p['pe_scale']
        return min(shift.min()*pe.max(),shift.max()*pe.min()) > -.96

    def start(self,center):
        k = self.k
        x = center.copy()
        x[k:k+3] = np.clip(x[k:k+3],-2.,2.)
        if not self.feasible(x):
            x[k:self.xprev] = 0.
        if not self.echoes:
            return x
        choices = [x[k:k+3].copy()]
        if self.nav_obs is not None:
            nav = np.clip(self.nav_obs-center[-3:],-2.,2.)
            choices.extend([nav,(nav+choices[0])*.5])
        best = np.inf
        state = x.copy()
        for d in choices:
            x[k:k+3] = d
            if not self.feasible(x):
                continue
            spin,ds,_,_ = self.reservoir(x)
            ratios = []
            for e,idx,y,sd in self.echoes:
                pred,_ = self.read(e,idx,x,spin,ds,False)
                ratios.append(np.mean(np.log1p(((y-pred)/(3*sd))**2)))
            score = np.mean(sorted(ratios)[:2])
            if score < best:
                best,state = score,x.copy()
        return state

    def normal(self,x,it):
        H = np.zeros((self.width,self.width))
        b = np.zeros(self.width)
        spin,ds,_,_ = self.reservoir(x)
        data = []
        for e,idx,y,sd in self.echoes:
            pred,jac = self.read(e,idx,x,spin,ds,True)
            residual = y-pred
            z = np.abs(residual)/sd
            med = np.median(z)/.67449
            data.append((e,jac,residual,sd,z,med))
        best = max(1.,min((row[-1] for row in data),default=1.))
        for e,jac,residual,sd,z,med in data:
            # Large coherent failures of one echo need a group weight.
            scale = max(1.,med*(.65 if it<2 else .36))
            relative = med/best
            reliability = 1/(1+(relative/(2.3 if it<2 else 1.75))**(4 if it<2 else 10))
            if it<2:
                weight = 1/(1+(z/(2.5*scale))**2)
            else:
                weight = 1/(1+(z/(3.45*scale))**8)
            weight *= reliability/(sd*scale)**2
            cols = self.cols[e]
            Jw = jac.T*weight
            H[np.ix_(cols,cols)] += Jw@jac
            b[cols] += Jw@residual
        if self.nav_obs is not None:
            sd = self.p['nav_sd']
            err = self.nav_obs-x[-3:]-x[self.k:self.k+3]
            precision = 1/(sd**2*(1+(err/(sd*3.6))**(2 if it<2 else 6)))
            for i in (self.k,self.xnav):
                b[i:i+3] += precision*err
                for j in (self.k,self.xnav):
                    H[i:i+3,j:j+3] += np.diag(precision)
        return H,b

    def step(self,t,y):
        p,k = self.p,self.k
        self.flip = p['flip'][:,t].copy()
        self.timing = p['timing'] if t else np.zeros_like(p['timing'])
        self.mix = p['mix'][:,t]
        self.nav_obs = p['delta'][t]
        if t and np.array_equal(self.nav_obs,p['delta'][t-1]):
            self.nav_obs = None
        self.echoes = []
        for e in range(3):
            v = y[e].ravel()
            idx = np.flatnonzero(np.isfinite(v))
            if len(idx):
                self.echoes.append((e,idx,v[idx],p['sd'][e]))
        self.predict(t)
        A = self.project(t)
        center = A@self.mean
        cross = A@self.cov
        C = A@cross.T
        eye = np.eye(self.width)
        L = cholesky((C+C.T)*.5+1.e-10*eye,lower=True,check_finite=False)
        x = self.start(center)
        # A displaced slice can have almost the same local excitation on
        # either side of an RF profile maximum. Resolve competing pose basins
        # before committing the shared calibration, especially at scan start.
        def fit(x):
            old = solve_triangular(L,x-center,lower=True,check_finite=False)
            for it in range(9):
                H,b = self.normal(x,it)
                chol = cholesky(eye+L.T@H@L,lower=True,check_finite=False)
                z = cho_solve((chol,True),L.T@(b+H@(x-center)),check_finite=False)
                proposal = center+L@z
                if np.any(np.abs(proposal[k:k+3])>2):
                    D = L[k:k+3]
                    S = cho_solve((chol,True),D.T,check_finite=False)
                    excess = proposal[k:k+3]-np.clip(proposal[k:k+3],-2.,2.)
                    z -= S@np.linalg.solve(D@S,excess)
                for _ in range(12):
                    new = center+L@z
                    if self.feasible(new):
                        break
                    z = (z+old)*.5
                else:
                    break
                move = np.linalg.norm(z-old)
                x,old = new,z
                if it>=3 and move < .015:
                    break
            loss = []
            spin,ds,_,_ = self.reservoir(x)
            for e,idx,obs,sd in self.echoes:
                residual = (obs-self.read(e,idx,x,spin,ds,False)[0])/sd
                loss.append(np.mean(np.minimum(residual**2,10.)))
            loss.sort()
            cost = sum(loss[:2])+.12*sum(loss[2:])+.003*(old@old)
            return cost,x,old,chol

        best = fit(x)
        if self.echoes and (t == 0 or best[0]>3.55):
            seed = x.copy()
            if self.nav_obs is not None:
                seed[k:k+3] = np.clip(self.nav_obs-center[-3:],-1.85,1.85)
            z0 = best[1][k+2]
            if t == 0:
                grid = [(x,z) for z in (-.22,.22,-.81,.81,-1.30,1.30)]
                grid.extend((seed,z) for z in (-.35,.35))
            else:
                grid = [(x,-z0), (x,2*round(z0)-z0), (seed,seed[k+2]),
                        (x,z0-.55), (x,z0+.55), (center,center[k+2])]
            for initial,dz in grid:
                if t and best[0] < 3.1:
                    break
                if abs(dz)>2.:
                    continue
                trial = initial.copy()
                trial[k+2] = dz
                if self.feasible(trial):
                    result = fit(trial)
                    if result[0]<best[0]:
                        best = result
        _,x,old,chol = best
        # Condition the full record using the local whitened information.
        gain = solve_triangular(L,cross,lower=True,check_finite=False)
        self.mean += gain.T@old
        self.cov -= gain.T@((eye-cho_solve((chol,True),eye,check_finite=False))@gain)
        self.cov = .5*(self.cov+self.cov.T)
        # Advance longitudinal magnetization and carry the previous endpoint,
        # including its covariance with every slowly varying calibration.
        _,_,new_m,dm = self.reservoir(x)
        transition = np.vstack([dm@A[self.spin_cols].toarray(),A[:k].toarray()])
        updated = transition@self.cov
        dest = slice(self.m,self.design)
        self.mean[dest] = np.r_[new_m,x[:k]]
        self.cov[dest,:] = updated
        self.cov[:,dest] = updated.T
        self.cov[dest,dest] = updated@transition.T
        return x[:k]


def recover(y, packet):
    model = Filter(packet)
    out = np.empty((2,*y.shape[1:]))
    m = model.split
    for t in range(y.shape[-1]):
        x = model.step(t,y[...,t])
        out[0,...,t] = (model.maps[:,1:1+m]@x[:m]).reshape(model.shape)
        out[1,...,t] = (model.maps[:,1+m:]@x[m:]).reshape(model.shape)
    return out
