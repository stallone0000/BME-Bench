from threadpoolctl import threadpool_limits
from functools import lru_cache
from scipy.special import logit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solve
threadpool_limits(limits=1, user_api="blas")


def normal(a,b):
    return solve(a,b,assume_a='pos',check_finite=False)


def modes(r, angle, order, freq):
    radial = np.polynomial.legendre.legvander(2*r-1, order)
    angular = angle[:,None]*np.arange(1,freq+1)
    circle = np.column_stack((np.ones(len(r)),np.sin(angular),np.cos(angular)))
    scale = np.hypot(np.arange(order+1)[:,None]/4.3,
                     np.r_[0,1:freq+1,1:freq+1][None,:]/2.25)
    return (radial[:,:,None]*circle[:,None,:]/(1+scale**7)).reshape(len(r),-1)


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
    H = modes(r,phi,8,5)[:,1:]
    V = modes(r,phi,5,3)
    return i,j,d,B,H,V


def field_features(cv,H):
    # Local and regional contacts have quite different correlation lengths.
    sc = cv.reshape(len(H),77)[:,37:74]
    sharp = sc/(sc+(1-sc)*1.7**12)
    return np.column_stack((H,sc[:,4:26]*.35,sharp[:,5:21].sum(1)*.2))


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
    design = np.vstack([A,A])
    design[len(i):,:k] *= -1
    y = np.r_[a,b]
    times = np.r_[t[i],t[j]]
    coef = np.zeros(len(ridge))
    prior = np.diag(ridge)
    for _ in range(7):
        mean = times*np.exp(np.clip(design@coef,-10,10))
        precision = design.T@(mean[:,None]*design)+prior
        delta = normal(precision,design.T@(y-mean)-coef*ridge)
        coef += delta/min(10,max(1.,np.max(abs(design@delta))/1.5))
        if np.max(abs(delta))<1.e-4:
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
        i,j,d,B,H,V = geometry(n,m)
        X = field_features(cv,H)
        F = B@X
        t = exposure.ravel()
        c = counts.reshape(-1,4)
        a,b = c[i,d], c[j,d-1]
        center,prec,tangent = joint_fit(F,V,t,i,j,a,b,d)
        tangent[:,:X.shape[1]] = -.5*(X[i]+X[j])

        # Linearize the full first-passage response, keeping the kinetic
        # likelihood as a correlated prior over the landscape coefficients.
        ids = trainset.descriptors[:,0].astype(int)-m
        success,trials = [np.bincount(ids,weights=y,minlength=(n-2)*m) for y in
                         (trainset.shot_results[:,1],trainset.shot_results.sum(1))]
        beta = center.copy()
        for _ in range(2):
            q,J = harmonic(B,np.exp(tangent@beta),m,tangent)
            var = np.maximum(q*(1-q),1.e-6)
            lhs = prec + J.T@((trials/var)[:,None]*J)
            rhs = J.T@((success-trials*q)/var)-prec@(beta-center)
            beta += normal(lhs,rhs)
        q = harmonic(B,np.exp(tangent@beta),m)
        self.logits = np.pad(logit(np.clip(q,1.e-10,1-1.e-10)),m)
        mu = np.exp(-(X@beta[:X.shape[1]])[m:-m])
        return (mu/mu.sum()).reshape(n-2,m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:,0].astype(int), None]
