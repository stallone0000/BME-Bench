    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        p = self.p
        kin = kinetics(p)
        if not step_idx:
            self.mu = np.array([[125.,125.,0.,0.,1.,0.,0.]])
            self.var = np.diag([0.,0.,0.,0.,.012,2.,0.])[None,:,:]
            self.weights = np.ones(1)
            self.labels = np.zeros((1,2),np.int64)
            self.jac = tangent(p.u_basal,p.isf_0,kin)
            self.noise = 3.
            self.last = cgm
            self.aci = 3.
            self.history = []
        else:
            self.mu,self.var,self.weights,self.labels = update(
                self.mu,self.var,self.weights,self.labels,self.jac,
                self.x,prev_u_rate,p.u_basal,p.isf_0,kin,
                cgm,self.noise,self.allow,step_idx)
            self.x = physio_step_rk2(self.x, prev_u_rate, p.u_basal,
                                     dt,p.isf_0,*kin)
            if np.isfinite(self.last+cgm) and abs(cgm-self.last)<12:
                self.noise += .025*(min(6.,abs(cgm-self.last)*1.03)-self.noise)
                self.noise = min(4.7,max(2.,self.noise))
            self.last = cgm
        self.allow = not announced_carbs_g
        self.x[3:] = self.weights @ self.mu[:,:4]
        self.P.fill(0.)
        self.inject_announced_meal(announced_carbs_g)
        if announced_carbs_g:
            self.mu[:,2] += .958*announced_carbs_g*p.k_carb/p.tau_m
            self.var[:,2,2] += .8*self.P[5,5]
        self.x[3:] = self.weights @ self.mu[:,:4]
        self.si_hat = self.weights @ self.mu[:,4]
        self.si_var = self.weights @ (self.var[:,4,4]+(self.mu[:,4]-self.si_hat)**2)
        # Mature only six-step predictions with the actual intervening commands.
        valid = np.isfinite(cgm) and abs(self.weights @ self.mu[:,6]) < 4
        if self.history:
            for entry in self.history:
                entry[0] = physio_step_rk2(entry[0], prev_u_rate, p.u_basal,
                                          dt,entry[1],*kin,1)
                entry[2] &= valid
        if len(self.history)==6:
            old,_,ok = self.history.pop(0)
            if ok and cgm < 165:
                self.aci = min(12.,max(1.,self.aci+.75*((old[4]-cgm>self.aci)-.1)))
        self.history.append([self.x.copy(),p.isf_0*self.si_hat,valid])
        h,q,self.spread = predict(self.x,self.mu,self.weights,self.var,
                                  p.u_basal,p.isf_0,kin,self.aci)
        return tuple(np.clip([self.x[3],h,q],15.,600.))


from numba import njit
import math


def tangent(base, f, kin):
    # Four linear transport columns around basal. Sensitivity and glucose
    # feedback are relinearized on the active trajectories.
    x = np.array([0.,0.,0.,132.,132.,0.,0.])
    j = np.eye(7)
    for i in range(4):
        v = x.copy()
        v[i+3] += 1
        j[:4,i] = physio_step_rk2(v,base,base,5.,f,*kin)[3:] - x[3:]
    j[4,4] = .994
    j[5,5] = .52
    return j


@njit
def update(M,V,W,L,J,x,u,base,f,kin,y,noise,allow,t):
    # Branch on sparse meal impulses and abrupt insertion/removal of sensor bias.
    n = len(W)
    means = np.empty((4*n,7))
    cov = np.empty((4*n,7,7))
    logw = np.empty(4*n)
    lab = np.empty((4*n,2),np.int64)
    cnt = 0
    a = J.copy()
    a[0,4] = -5*f*x[2]*(x[3]/(x[3]+120.))*(255/135)
    a[1,4] = a[0,4]*(2.5/kin[2])
    a[0,0] += a[0,4]*120/(x[3]*(x[3]+120))
    if x[3]>200:
        a[0,0] -= .0025
    for i in range(n):
        state = x.copy()
        state[3:] = M[i,:4]
        for meal in range(2):
            if meal and (not allow or (L[i,0]>0 and t-L[i,0]<7)):
                continue
            prior = math.log(W[i]+1e-100)
            v = V[i].copy()
            if meal:
                state[5] += 103./kin[3]
                v[2,2] += (55./kin[3])**2
                prior += math.log(.016)
            pred = physio_step_rk2(state,u,base,5.,f*M[i,4],*kin)
            m = M[i].copy()
            m[:4] = pred[3:]
            m[4] += .006*(1-m[4])
            m[5] *= .52
            v = a @ v @ a.T
            v[0,0] += .055
            v[1,1] += .015
            v[4,4] += .000123
            v[5,5] += (.78*noise)**2*.73
            active = L[i,1]>0
            residual = y-m[1]-m[5]-m[6]
            # A contact fault cannot explain an arbitrarily long excursion.
            # Close stale offsets and let the continuous state reconcile the
            # recovered reading without spuriously charging the stomach.
            expired = active and t-L[i,1]>=10
            for toggle in range(2):
                if expired and not toggle:
                    continue
                if toggle and not expired and (not np.isfinite(y) or
                               (not active and abs(residual)<8)):
                    continue
                r = m.copy()
                c = v.copy()
                w = prior
                label = L[i,1]
                if toggle:
                    c[6,:] = 0.
                    c[:,6] = 0.
                    if active:
                        r[6] = 0.
                        label = 0
                        if expired:
                            g = .9*m[6]
                            r[0] += g
                            r[1] += g
                            c[0,0] += 48.
                            c[1,1] += 36.
                            c[1,0] += 30.
                            c[0,1] += 30.
                            w += math.log(.0001)
                        else:
                            w += math.log(.18)
                    else:
                        r[6] = math.copysign(31.,residual)
                        c[6,6] = 8.**2
                        label = t
                        w += math.log(.003)
                elif active:
                    w += math.log(.82 if t-label<9 else .24)
                if np.isfinite(y):
                    z = y-r[1]-r[5]-r[6]
                    ph = c[:,1]+c[:,5]+c[:,6]
                    s = ph[1]+ph[5]+ph[6]+(.63*noise)**2
                    w -= .5*(z*z/s+math.log(s))
                    for j in range(7):
                        r[j] += ph[j]*z/s
                        for k in range(7):
                            c[j,k] -= ph[j]*ph[k]/s
                r[2] = max(0.,r[2])
                r[3] = max(0.,r[3])
                r[4] = max(.74,min(1.26,r[4]))
                means[cnt] = r
                cov[cnt] = c
                lab[cnt,0] = t if meal else L[i,0]
                lab[cnt,1] = label
                logw[cnt] = w
                cnt += 1
    order = np.argsort(-logw[:cnt])
    keep = np.empty(min(cnt,16),np.int64)
    size = 0
    # Collapse old, equivalent event histories to free space for new jumps.
    for idx in order:
        equiv = False
        for j in range(size):
            k = keep[j]
            if (lab[idx,1]==lab[k,1] and
                (lab[idx,0]==lab[k,0] or max(lab[idx,0],lab[k,0])<t-18)
                and abs(means[idx,2]-means[k,2])<.045
                and abs(means[idx,4]-means[k,4])<.024
                and abs(means[idx,3]-means[k,3])<.05):
                equiv = True
                logw[k] += math.log1p(math.exp(logw[idx]-logw[k]))
                break
        if not equiv:
            keep[size] = idx
            size += 1
            if size == len(keep):
                break
    take = keep[:size]
    weights = np.exp(logw[take]-logw[order[0]])
    return means[take],cov[take],weights/weights.sum(),lab[take]


@njit
def travel(x,u,b,f,kin,n):
    for _ in range(n):
        x = physio_step_rk2(x,u,b,5.,f,*kin,1)
    return x


@njit
def predict(x,M,W,V,b,f,kin,aci):
    # Marginalize event time for the mean. For the lower decile, propagate
    # correlated uncertainty in glucose, appearance, and sensitivity.
    h = 0.
    ends = np.zeros(len(W))
    sd = np.zeros(len(W))
    gradient = np.zeros(7)
    tm = kin[3]
    gradient[0] = .79
    gradient[2] = tm*.84*(1-(1+120/tm)*math.exp(-120/tm))
    gradient[3] = tm*.84*(1-math.exp(-120/tm))
    for i in range(len(W)):
        z = x.copy()
        z[3:] = M[i,:4]
        h += W[i]*travel(z,b,b,f*M[i,4],kin,12)[3]
        ends[i] = travel(z,0.,b,f*M[i,4],kin,24)[3]
        gradient[4] = (travel(z,0.,b,f*(M[i,4]+.05),kin,24)[3]-ends[i])*20
        sd[i] = math.sqrt(max(0.,gradient @ V[i] @ gradient)+(.65*aci)**2)
    lo,hi = 15.,600.
    for _ in range(13):
        mid = .5*(lo+hi)
        prob = 0.
        for i in range(len(W)):
            prob += W[i]*.5*math.erfc((ends[i]-mid)/(1.4142*sd[i]))
        if prob < .1:
            lo = mid
        else:
            hi = mid
    return h,lo,max(0.,W@ends-lo)
