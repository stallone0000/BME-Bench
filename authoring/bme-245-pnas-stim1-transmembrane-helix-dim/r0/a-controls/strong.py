from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter
from scipy.special import logit,expit

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        # Reversible projection of empirical rates plus regularization of
        # neighboring free-energy gradients on a cylinder.
        n,m = exposure.shape
        k = np.arange(n*m).reshape(n,m)
        i = np.r_[k[:-1].ravel(),k.ravel()]
        j = np.r_[k[1:].ravel(),np.roll(k,-1,axis=1).ravel()]
        d = np.where(np.arange(len(i))<(n-1)*m,1,3)
        e = np.arange(len(i))
        B = coo_matrix((np.r_[np.ones(len(e)),-np.ones(len(e))],
                        (np.r_[e,e],np.r_[i,j])),shape=(len(e),n*m)).tocsr()
        t = exposure.ravel()
        c = counts.reshape(-1,4)
        a,b = c[i,d]+.5,c[j,d-1]+.5
        w = a*b/(a+b)*(t[i]*t[j]>0)
        y = np.log(a*np.maximum(t[j],.1)/(b*np.maximum(t[i],.1)))
        L = B.T@B
        u = spsolve(B.T@B.multiply(w[:,None])+4*(L@L)+.01*eye(n*m),B.T@(w*y))
        # Estimate anisotropic diffusion separately from the PMF.
        du = .5*(B@u)
        total = t[i]*np.exp(du)+t[j]*np.exp(-du)
        g = np.zeros(len(e))
        for direction in (1,3):
            mask = d==direction
            def smooth(arr):
                return gaussian_filter(arr[mask].reshape(-1,m),.96,
                                       mode=('nearest','wrap')).ravel()
            g[mask] = (smooth(a+b-1)+.1)/(smooth(total)+.1)
        g *= np.exp(-.5*(u[i]+u[j]))
        A = (B.T@B.multiply(g[:,None])).tocsr()[m:-m]
        p = spsolve(A[:,m:-m],-np.asarray(A[:,-m:].sum(1)).ravel())
        # Penalized binomial fit of a low-frequency logit discrepancy,
        # centered on the absorbing solution and periodic in registry.
        ids = trainset.descriptors[:,0].astype(int)-m
        sc = trainset.shot_results
        x = np.linspace(-1,1,n)[1:-1].repeat(m)
        phi = np.tile(np.arange(m)*2*np.pi/m,n-2)
        features = np.column_stack([np.ones_like(x),x,x**2,np.sin(phi),np.cos(phi),
                                  x*np.sin(phi),x*np.cos(phi),np.sin(2*phi),np.cos(2*phi)])
        V = features[ids]
        z = logit(np.clip(p,1e-8,1-1e-8))
        beta = np.zeros(V.shape[1])
        reg = np.diag([30,60,100,55,55,90,90,100,100])
        for _ in range(5):
            q = expit(z[ids]+V@beta)
            hess = V.T@((2*q*(1-q))[:,None]*V)+reg
            beta += np.linalg.solve(hess,V.T@(sc[:,1]-2*q)-reg@beta)
        self.logits = np.pad(z+features@beta,m)
        mu = np.exp(-u[m:-m])
        return (mu/mu.sum()).reshape(n-2,m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:,0].astype(int),None]
