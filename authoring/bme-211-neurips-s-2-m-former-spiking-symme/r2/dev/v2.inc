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
        if it in (2,5,9):
            # Compare residual energies after elimination of the pickup.
            scores = []
            for lag in range(-2,3):
                a1,b1 = profile(x,(time+lag).clip(0,n-1))
                scores.append(packet(a1-2*b1/gain))
            proposed = np.argmin(scores,axis=0)-2
            shifts = np.clip(proposed-proposed[:,:1],-2,2)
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
        cost = (.5*(err/sigma)**2+np.log(sigma))*valid[...,None]
        cost -= cost.min(axis=-1,keepdims=True)
        lik = np.exp(-np.minimum(cost/temp, min(55,1.25*1.6**it)))
        prob = posterior(lik.reshape(n,64,8),h,pi).reshape(n,4,16,8)
        whitened = (prob*(err/sigma)**2).sum(-1)
        power = packet(np.minimum(whitened,4.).sum(-1))/np.maximum(1,packet(valid.sum(-1)))
        absolute = np.log(gain[::32])+.5*np.log(np.maximum(.1,power)/(.83 if it>3 else .97))
        residual = (prob*err).sum(-1)
        variance = (prob*(err-residual[...,None])**2).sum(-1)
        w = valid[...,None]*prob/(sigma**2+variance[...,None])
        if it < 11:
            # Compare the two return paths using their state-marginal residuals.
            if it in (1,3,6,9):
                scores = []
                for alt in (0,1):
                    change = table[alt]-table[routes,bank].repeat(32,0)
                    alt_err = err+v*change[...,None]
                    scores.append(packet((np.minimum((alt_err**2).min(-1),5.)*valid).sum(-1)))
                routes = (scores[1]<scores[0]).astype(int)
                u = loading()
                err = pred + v*u - (y/gain[...,None])[...,None]
            # Joint regression for two intercepts and a shared loading slope.
            a = w*v*v
            b0 = -w*v*err
            den = (a*contrast**2).sum((0,3))+60.
            num = (b0*contrast).sum((0,3))+60.*(.9-beta)
            blocks = []
            for k in (0,1):
                keep = (routes==k).repeat(32,0)[...,None]
                diag = (keep*a.sum(-1)).sum(0)+50.
                cross_term = (keep*(a*contrast).sum(-1)).sum(0)
                rhs = (keep*b0.sum(-1)).sum(0)
                den -= cross_term**2/diag
                num -= rhs*cross_term/diag
                blocks.append((diag,cross_term,rhs))
            step = np.clip(num/den,-.12,.12) if it >= 2 else 0.
            beta = np.clip(beta+step,.6,1.2)
            for k,(diag,cross_term,rhs) in enumerate(blocks):
                table[k] += 1.18*(rhs-cross_term*step)/diag
            table = np.clip(table/table.mean(-1,keepdims=True),.05,2.)
            u = loading()
        G,b,cross,obs,energy = project(fields,w,u)
        x,factor = fit()
    return x[:,:8],prob[...,0].reshape(n,64).copy(),factor
