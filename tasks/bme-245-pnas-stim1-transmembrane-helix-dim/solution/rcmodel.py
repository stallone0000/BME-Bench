from threadpoolctl import threadpool_limits
from functools import lru_cache
from scipy.special import logit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solve
threadpool_limits(limits=1, user_api="blas")


def normal(a,b):
    return solve(a,b,assume_a='pos',check_finite=False)


def modes(n, m, mobility=False):
    # Discrete orthogonal polynomials avoid endpoint amplification on a
    # finite row grid. Normalize to unit RMS, including the circular modes.
    x = np.linspace(-1., 1., n)
    radial = np.linalg.qr(np.polynomial.legendre.legvander(x, n-1))[0] * np.sqrt(n)
    phi = np.arange(m) * (2*np.pi/m)
    columns = []
    for freq in range((m-1)//2 + 1):
        angular = [np.ones(m)] if freq == 0 else [
            np.sqrt(2)*np.cos(freq*phi), np.sqrt(2)*np.sin(freq*phi)]
        for degree in range(n):
            if mobility:
                radius = np.hypot(degree/4, freq/3)
                if radius > 1:
                    continue
                scale = 1/(1 + (1.7*radius)**6)
            elif not freq:
                # Keep every radial degree. A soft high-order penalty
                # allows sharp common barriers without fitting row noise.
                if degree == 0:
                    continue  # additive energy gauge
                scale = .5 / np.hypot(1, (degree/5)**4)
                if degree == 1:
                    scale *= .6
            else:
                radius = np.hypot(degree/8, freq/5)
                if radius > 1:
                    continue
                # Penalize mixed variation more than common phase shifts.
                # In particular, linear phase shear is confounded with U.
                amplitude = .5 if degree == 0 else .10
                scale = amplitude / (1 + (1.9*radius)**6)
            for wave in angular:
                columns.append(scale * np.outer(radial[:,degree], wave).ravel())
    return np.column_stack(columns)


@lru_cache(None)
def geometry(n,m):
    k = np.arange(n*m).reshape(n,m)
    i = np.r_[k[:-1].ravel(),k.ravel()]
    j = np.r_[k[1:].ravel(),np.roll(k,-1,1).ravel()]
    d = np.where(np.arange(len(i))<(n-1)*m,1,3)
    B = csr_matrix((np.tile([1.,-1.],len(i)),
                    np.column_stack((i,j)).ravel(),2*np.arange(len(i)+1)),
                   shape=(len(i),n*m))
    r = (k.ravel()//m)/(n-1)
    phi = (k.ravel()%m)*(2*np.pi/m)
    H = modes(n,m)
    V = modes(n,m,mobility=True)
    x = 2*r-1
    archive = np.column_stack((np.ones(len(r)),x,np.cos(phi),np.sin(phi)))
    return i,j,d,B,H,V,x[:,None]*archive,archive[m:-m]


def field_features(cv,H):
    # Exchangeable residue effects and collective contacts. Use the
    # supplied switch directly, with no second distance threshold.
    backbone, side = np.split(cv.reshape(len(H),77)[:,:74], 2, axis=1)
    collective = np.column_stack((backbone.mean(1), side.mean(1)))
    return np.column_stack((H, .15*(side-side.mean(1,keepdims=True)), collective))


def joint_fit(F, V, t, i, j, a, b, d):
    # Joint log-linear Poisson model. Entirely unobserved edges borrow
    # strength through the basis. Single-sided ones still constrain drift.
    k = F.shape[1]
    h = V.shape[1]
    A = np.zeros((len(i), k+2*h))
    A[:,:k] = F*.5
    ridge = np.ones(A.shape[1])
    ridge[k:] = 7.
    for axis, start in ((1,k),(3,k+h)):
        take = d==axis
        A[take,start:start+h] = V[i[take]]
        ridge[start] = .25
    energy = A[:,:k]
    diffusion = A[:,k:]

    def both_directions(vector):
        drift = energy @ vector[:k]
        common = diffusion @ vector[k:]
        return np.concatenate((common+drift, common-drift))

    y = np.r_[a,b]
    times = np.r_[t[i],t[j]]
    # All coefficients have zero prior mean. The four nuisance columns
    # share the same exchangeable ridge as the scaled energy basis.
    coef = np.zeros(len(ridge))
    prior = np.diag(ridge)
    # Marginalize partial logging over a broad range of retained fractions.
    fractions = np.array([1.,.075,.145,.215,.285])[:,None]
    logmix = np.log(np.array([.90,.025,.025,.025,.025]))[:,None]
    offset = logmix + y*np.log(fractions)
    for step in range(11):
        mean = times*np.exp(np.clip(both_directions(coef),-10,10))
        if step >= 3:
            logw = offset - fractions*mean
            weights = np.exp(logw-logw.max(axis=0))
            mean *= (fractions*weights).sum(axis=0)/weights.sum(axis=0)
        # Reversing an edge flips just the energy block. Combine both
        # observations before forming the symmetric information matrix.
        forward, reverse = mean.reshape(2,-1)
        weighted = A*np.sqrt(forward+reverse)[:,None]
        precision = weighted.T@weighted + prior
        cross = energy.T @ ((forward-reverse)[:,None]*diffusion)
        precision[:k,k:] = cross
        precision[k:,:k] = cross.T
        pos, neg = (y-mean).reshape(2,-1)
        score = np.r_[energy.T@(pos-neg), diffusion.T@(pos+neg)]
        delta = normal(precision,score-coef*ridge)
        coef += delta/max(1.,np.max(abs(both_directions(delta)))/1.5)
        if step >= 5 and np.max(abs(delta))<1.e-4:
            break
    return coef,precision,A


def harmonic(B, g, m, tangent=None):
    interior = B[:,m:-m]
    weighted = interior.T.multiply(g)
    lu = splu((weighted@interior).tocsc())
    rhs = -np.asarray((weighted@B[:,-m:]).sum(axis=1)).ravel()
    q = lu.solve(rhs)
    if tangent is None:
        return q
    jump = B@np.r_[np.zeros(m),q,np.ones(m)]
    J = lu.solve(-weighted@(jump[:,None]*tangent))
    return q,J


class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n,m = exposure.shape
        i,j,d,B,H,V,U,W = geometry(n,m)
        X = field_features(cv,H)
        k = X.shape[1]
        F = B@np.column_stack((X,U))
        c = counts.reshape(-1,4)
        center,prec,tangent = joint_fit(F,V,exposure.ravel(),i,j,c[i,d],c[j,d-1],d)
        tangent[:,:k] = -.5*(X[i]+X[j])
        tangent[:,k:k+U.shape[1]] = 0.  # restraint released at launch

        ids = trainset.descriptors[:,0].astype(int)-m
        self.visits = np.bincount(ids,minlength=len(W))
        b = trainset.shot_results[:,1]
        hits = np.bincount(ids,weights=b,minlength=len(W))
        splits = np.bincount(ids,weights=b==1,minlength=len(W))
        beta = center.copy()
        eta = np.zeros(W.shape[1])
        penalty = np.diag([.5,1.5,2.,2.])
        # Fisher scoring for the retained pair distribution. Sufficient
        # statistics are B count and split flag. Their covariance couples
        # the launch filter to the response of the physical network.
        for _ in range(8):
            q,J = harmonic(B,np.exp(tangent@beta),m,tangent)
            v = np.maximum(q*(1-q),1.e-12)
            J /= v[:,None]
            split = 2*v*np.exp(W@eta)
            z = 1-2*v+split
            h = split/z
            a = h + 2*q*q/z
            t = self.visits
            cross = J.T@((t*h*(1-a))[:,None]*W)
            lhs = np.block([
                [prec + J.T@((t*(2*a-h-a*a))[:,None]*J), cross],
                [cross.T, penalty + W.T@((t*h*(1-h))[:,None]*W)]])
            rhs = np.r_[J.T@(hits-t*a)-prec@(beta-center),
                        W.T@(splits-t*h)-penalty@eta]
            step = normal(lhs,rhs)
            norm = np.max(np.abs(step))
            step /= max(1.,norm/1.25)
            beta += step[:len(beta)]
            eta += step[len(beta):]
            if norm < 1.e-3:
                break
        q = harmonic(B,np.exp(tangent@beta),m)
        self.logits = np.pad(logit(np.clip(q,1.e-10,1-1.e-10)),m)
        mu = np.exp(-(X@beta[:X.shape[1]])[m:-m])
        return (mu/mu.sum()).reshape(n-2,m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:,0].astype(int), None]
