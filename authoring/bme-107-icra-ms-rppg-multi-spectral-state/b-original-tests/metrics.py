import numpy as np


def errors(p, r, head, q, f, clean):
    def relative(x,y):
        return np.linalg.norm(x-y)/np.linalg.norm(y)
    def contrast(x):
        return x - x.mean(axis=1,keepdims=True)
    def centered(x):
        return x-x.mean()
    x,y = centered(head), centered(clean)
    rho = x@y/max(1e-15,np.linalg.norm(x)*np.linalg.norm(y))
    return np.array([relative(p,q), relative(np.diff(p,axis=0),np.diff(q,axis=0)),
                     relative(contrast(p),contrast(q)),1-rho,
                     np.mean(abs(r-f)),np.mean(abs((r[15:]-r[:-15])-(f[15:]-f[:-15])))])
