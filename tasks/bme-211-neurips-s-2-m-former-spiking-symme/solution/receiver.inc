    def restore(self, record):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="blas"):
            return infer(**record)

    def propagate(self, record, mean, state):
        return histories(mean, state)


import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
from numba import njit


@njit
def posterior(cost, h, pi):
    n,c,s = cost.shape
    out = np.empty_like(cost)
    for j in range(c):
        f = pi.copy()
        b = np.ones(s)
        for i in range(n):
            z = 0.
            for l in range(s):
                f[l] = ((1-h)*f[l]+h*pi[l])*cost[i,j,l]
                z += f[l]
            for l in range(s):
                f[l] /= z
                out[i,j,l] = f[l]
        for i in range(n-1,-1,-1):
            z = 0.
            average = 0.
            for l in range(s):
                out[i,j,l] *= b[l]
                z += out[i,j,l]
                b[l] *= cost[i,j,l]
                average += b[l]*pi[l]
            for l in range(s):
                b[l] = h+(1-h)*b[l]/average
                out[i,j,l] /= z
    return out


def prior(ar, sd):
    n,d = sd.shape
    rows = np.zeros((n,d,2*d+1))
    prec = sd**-2
    terms = [np.ones(d),-ar[:,0],-ar[:,1]]
    for j in range(3):
        for i in range(j+1):
            rows[:n-j,:,(j-i)*d] += terms[i]*terms[j]*prec[j:]
    return rows


def smooth(base, weights, target):
    n,d,_ = base.shape
    diag = weights
    rows = base.copy()
    for j in range(d):
        rows[:,j,:d-j] += diag[:,j:,j]
    factor = cholesky_banded(rows.reshape(n*d,-1).T,lower=True,check_finite=False)
    rhs = target.ravel()
    x = cho_solve_banded((factor,True),rhs,check_finite=False)
    return x.reshape(n,d),factor


def histories(mean, factor):
    # Draw with the inverse transpose of the information square root.
    k = len(factor)-1
    upper = np.zeros_like(factor)
    for j in range(k+1):
        upper[k-j,j:] = factor[j,:factor.shape[1]-j]
    eps = np.random.default_rng(163).normal(size=(factor.shape[1],4))
    z = solve_banded((0,k),upper,eps,check_finite=False)
    z = z.T.reshape(4,len(mean),10)[:,:,:8]
    return mean+np.concatenate((z,-z))


def align(y, design, valid, u):
    # Remove a bank-local nuisance direction before clock synchronization.
    a = design.reshape(4,16,10)
    a = a - a.mean(1)[:,None,:]
    q = y - valid*u*((u*y).sum(-1)/np.maximum((valid*u*u).sum(-1),.1))[...,None]
    p = np.linalg.solve(a.transpose(0,2,1)@a+2*np.eye(10),a.transpose(0,2,1))
    r = (q.transpose(1,0,2) @ p.transpose(0,2,1)).reshape(4,-1,32,10)
    r /= np.sqrt(1+(r*r).sum(-1,keepdims=True))
    # Score all six pairwise agreements on a common interior.
    grid = np.indices((5,5,5)).reshape(3,-1).T-2
    grid = np.column_stack((np.zeros(125,int),grid))
    score = np.zeros((r.shape[1],125))
    for i in range(4):
        for j in range(i):
            cross = np.stack([(r[i,:,4:28]*r[j,:,4+k:28+k]).sum((1,2)) for k in range(-4,5)],1)
            score += cross[:,grid[:,i]-grid[:,j]+4]
    return grid[score.argmax(1)]


def initialize(y, valid):
    # Estimate two return patterns from packet-wise common mode regressions.
    r = y.sum(-1) / np.maximum(1,valid.sum(-1))
    def accum(x):
        return x.reshape(-1,32,4,16).sum(1)
    power = accum(valid*r[...,None]**2)
    slope = (accum(y*r[...,None])+25)/(power+25)
    slope = np.clip(slope,.1,2.)
    routes = np.zeros(slope.shape[:2],int)
    table = np.empty((2,4,16))
    for j in range(4):
        m = slope[:,j]
        center = m.mean(0)
        _,_,vh = np.linalg.svd(m-center,full_matrices=False)
        label = (m-center)@vh[0] > 0
        for _ in range(6):
            for k in range(2):
                sel = label==k
                table[k,j] = (m[sel].sum(0)+center)/(sel.sum()+1)
            d = ((m[:,None]-table[:,j])**2).sum(-1)
            label = d[:,1]<d[:,0]
        routes[:,j] = label
    return routes, table


@njit
def emissions(err, valid, sigma, temp, cap):
    inv = .5/sigma**2
    logs = np.log(sigma)
    out = np.empty(err.shape)
    for t in range(len(err)):
        for j in range(4):
            for c in range(16):
                if not valid[t,j,c]:
                    for k in range(8):
                        out[t,j,c,k] = 1.
                    continue
                floor = np.inf
                for k in range(8):
                    z = err[t,j,c,k]**2*inv[k] + logs[k]
                    out[t,j,c,k] = z
                    floor = min(floor,z)
                for k in range(8):
                    out[t,j,c,k] = np.exp(-min(cap,(out[t,j,c,k]-floor)/temp))
    return out


@njit
def statistics(prob, err, valid, sigma, v, contrast, routes):
    # Noise-scale evidence, precision for the next source fit, and
    # sufficient statistics of the two-path loading regression.
    w = np.zeros(err.shape)
    sig2 = sigma**2
    power = np.zeros(routes.shape)
    norms = np.zeros((2,4,16))
    cross = np.zeros((2,4,16))
    rhs = np.zeros((2,4,16))
    den = np.zeros((4,16))
    num = np.zeros((4,16))
    for t in range(len(err)):
        for j in range(4):
            r = routes[t//32,j]
            z = v[t,j,0,0]
            for c in range(16):
                if not valid[t,j,c]:
                    continue
                avg = square = whitened = 0.
                for k in range(8):
                    e = err[t,j,c,k]
                    p = prob[t,j,c,k]
                    avg += p*e
                    square += p*e*e
                    whitened += p*e*e/sig2[k]
                variance = max(0.,square-avg*avg)
                power[t//32,j] += min(whitened,4.)
                for k in range(8):
                    val = prob[t,j,c,k]/(sig2[k]+variance)
                    w[t,j,c,k] = val
                    a = val*z*z
                    b = -val*z*err[t,j,c,k]
                    norms[r,j,c] += a
                    cross[r,j,c] += a*contrast[k]
                    rhs[r,j,c] += b
                    den[j,c] += a*contrast[k]**2
                    num[j,c] += b*contrast[k]
    return w,power,norms,cross,rhs,den,num


def infer(y,lead,sd,ar,sigma,contact,montage):
    h,pi = contact[0],contact[1:]
    n = len(y)
    valid = np.isfinite(y).reshape(n,4,16)
    y = np.nan_to_num(y).reshape(n,4,16)
    fields = lead.transpose(1,0,2).copy()
    avg = pi @ fields
    base = prior(ar,sd)
    bank = np.arange(4)
    time = np.arange(n)[:,None]
    routes, table = initialize(y,valid)
    beta = np.full((4,16),.9)
    contrast = np.array([0.,.48,-.22,-.26,-.31,-.24,-.29,-.35])

    def loading():
        return table[routes,bank].repeat(32,0)[...,None] + beta[...,None]*contrast

    u = loading()
    shifts = align(y,avg,valid,u@pi)
    gain = np.ones((n,4))
    grid = np.array([.62,1.,1.46])[np.indices((3,)*4).reshape(4,-1).T]
    log_grid = np.log(grid)
    inverse = 1/grid
    products = (inverse[:,None,:]*inverse[:,:,None]).reshape(-1,16)

    def indices():
        return (time + shifts.repeat(32,0)).clip(0,n-1)

    def project(design,w,load):
        # Per observed bank and row, profile out a free pickup amplitude.
        mat = design.reshape(4,-1,10)
        outer = (mat[...,None,:]*mat[...,None]).reshape(4,-1,100)
        def mul(a,b):
            return (a.reshape(n,4,-1).transpose(1,0,2)@b).transpose(1,0,2)
        gram = mul(w,outer).reshape(n,4,10,10)
        cross = mul(w*load,mat)
        rhs = mul(w*y[...,None],mat)
        wu = w*load
        norm = (wu*load).sum((-1,-2))+.015
        obs = (wu.sum(-1)*y).sum(-1)/norm
        gram -= cross[...,None,:]*(cross/norm[...,None])[...,None]
        rhs -= cross*obs[...,None]
        energy = (w.sum(-1)*y*y).sum(-1)-obs**2*norm
        return gram,rhs,cross/norm[...,None],obs,energy

    def fit():
        packed = np.concatenate([G.reshape(n,4,100),b/gain[...,None]],-1)
        out = np.zeros((n,110))
        for j,idx in enumerate(indices().T):
            np.add.at(out,idx,packed[:,j])
        return smooth(base,out[:,:100].reshape(n,10,10),out[:,100:])

    def profile(x,idx):
        z = x[idx]
        return ((z[...,None,:]@G)[...,0,:]*z).sum(-1), (z*b).sum(-1)

    def packet(z):
        return z.reshape(-1,32,4).sum(1)

    G,b,cross,obs,energy = project(avg[:,None],valid[...,None]/1.8,(u@pi)[...,None])
    x,factor = fit()
    for it in range(12):
        if it in (2,6):
            # Refit a shared source for each timing hypothesis. Changing the
            # master relative to the other banks shifts all three slaves.
            best = np.full(len(shifts),np.inf)
            chosen = shifts.copy()
            for channel in range(4):
                for lag in range(-2,3):
                    candidate = shifts.copy()
                    candidate[:,channel] = lag
                    candidate -= candidate[:,:1].copy()
                    use = np.all(np.abs(candidate)<=2,axis=1)
                    if channel:
                        use &= shifts[:,channel]!=lag
                    active = np.flatnonzero(use)
                    if not len(active):
                        continue
                    rows = 32*active[:,None,None]+np.arange(3,29)[None,:,None]-candidate[use,None,:]
                    mat = G[rows,bank].sum(2)+.08*np.eye(10)
                    vec = b[rows,bank]
                    gram = -(vec@np.linalg.solve(mat,vec.swapaxes(-1,-2))).sum(1)
                    gram[:,bank,bank] += energy[rows,bank].sum(1)
                    dist = (gram.reshape(-1,16)@products.T)*np.exp(2*log_grid.mean(1))
                    cost = dist.min(1)
                    take = cost < best[use]
                    chosen[active[take]] = candidate[active[take]]
                    best[active[take]] = cost[take]
            shifts = chosen
        idx = indices()
        aa,bb = profile(x,idx)
        slope = np.clip(packet(bb)/np.maximum(packet(aa),1),.25,2.5)
        logs = np.log(slope)
        # On the shared interior, minimizing the spatial residual over
        # sources gives a quadratic in the four reciprocal gains.
        rows = (time-shifts.repeat(32,0)).clip(0,n-1).reshape(-1,32,4)[:,2:-2]
        gg = G[rows,bank].sum(2)+.08*np.eye(10)
        bb = b[rows,bank]
        q = -(bb@np.linalg.solve(gg,bb.swapaxes(-1,-2))).sum(1)
        q[:,bank,bank] += energy[rows,bank].sum(1)
        cost = np.log(np.maximum(1.e-6,q.reshape(-1,16)@products.T))
        cost += 2*log_grid.mean(1)
        cost += (.3 if it<3 else .005)*(logs.mean(1,keepdims=True)-log_grid.mean(1))**2
        if it >= 3:
            # Ratio evidence alone cannot disambiguate an entire packet
            # changing range. Exploit the input-referred noise scale.
            white = (x-np.roll(x,1,0)*ar[:,0]-np.roll(x,2,0)*ar[:,1])/sd
            scale = np.sqrt((white.reshape(-1,32,10)[:,4:-4]**2).mean((1,2))/.76)
            est = logs.mean(1)+np.log(scale)
            cost += 3.8*(log_grid.mean(1)-(.62*est+.38*absolute.mean(1))[:,None])**2
        nominal = grid[cost.argmin(1)]
        if it >= 10:
            nominal = nominal * np.clip(1+.68*(slope/nominal-1),.983,1.017)
        gain = nominal.repeat(32,0)
        x,factor = fit()
        z = x[idx]
        ref = obs-gain*(cross*z).sum(-1)
        pred = (z.transpose(1,0,2) @ fields.reshape(4,-1,10).transpose(0,2,1))
        pred = pred.transpose(1,0,2).reshape(n,4,16,8)
        v = (ref/gain)[...,None,None]
        err = pred + v*u - (y/gain[...,None])[...,None]
        temp = max(1.15,4.-.48*it)
        lik = emissions(err,valid,sigma,temp,min(55.,1.25*1.6**it))
        prob = posterior(lik.reshape(n,64,8),h,pi).reshape(n,4,16,8)
        if it in (1,3,6,9):
            # Compare reference paths using the closest contact response.
            scores = []
            for alt in (0,1):
                change = table[alt]-table[routes,bank].repeat(32,0)
                alt_err = err+v*change[...,None]
                scores.append(packet((np.minimum((alt_err**2).min(-1),5.)*valid).sum(-1)))
            routes = (scores[1]<scores[0]).astype(int)
            u = loading()
            err = pred + v*u - (y/gain[...,None])[...,None]
        w,power,norms,cor,rhs,den,num = statistics(prob,err,valid,sigma,v,contrast,routes)
        power /= np.maximum(1,packet(valid.sum(-1)))
        absolute = np.log(gain[::32])+.5*np.log(np.maximum(.1,power)/(.83 if it>3 else .97))
        if it < 11:
            # Joint regression for two intercepts and a shared loading slope.
            norms += 50.
            den += 60. - (cor**2/norms).sum(0)
            num += 60.*(.9-beta) - (rhs*cor/norms).sum(0)
            step = np.clip(num/den,-.12,.12) if it >= 2 else 0.
            beta = np.clip(beta+step,.6,1.2)
            table += 1.18*(rhs-cor*step)/norms
            table = np.clip(table/table.mean(-1,keepdims=True),.05,2.)
            u = loading()
        G,b,cross,obs,energy = project(fields,w,u)
        x,factor = fit()
    return x[:,:8],prob[...,0].reshape(n,64).copy(),factor
