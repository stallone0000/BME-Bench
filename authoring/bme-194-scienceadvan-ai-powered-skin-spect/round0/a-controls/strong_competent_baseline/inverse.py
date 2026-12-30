import numpy as np

def fit_lamp(opt):
    # Robust M-estimation on all reference traces
    U, y = opt["modes"], np.log(opt["witness"])
    beta = np.median(y,axis=0)@np.linalg.pinv(U.T)
    for _ in range(7):
        w = np.minimum(1, 1.45*opt["ref"]/np.maximum(1e-12,abs(y-beta@U.T)))
        beta = np.linalg.solve(U.T@(w.sum(0)[...,None]*U),((w*y).sum(0)@U)[...,None])[...,0]
    return np.exp(beta@U.T)


def clean(p):
    p = np.clip(p,.002,.998)
    t = p[...,2:4].sum(-1,keepdims=True)
    p[...,2:4] *= t.clip(.11,.99)/t
    return p


def restore(path, mixed, gain):
    opt = path.optics
    B = opt["basis"]
    h,w,k = mixed.shape
    sigma = opt["sd"]/(path.calibration.white_image*gain)
    ok = (path.raw>0)&(path.raw<=1000)
    # Exact scan matrices, replicated edges
    H = np.zeros((k,w,w))
    ix = np.arange(w)
    for j in range(-2,3):
        H[:,ix,(ix+j).clip(0,w-1)] += opt["psf"][:,j+2,:].T
    D = np.diff(np.eye(w),axis=0)
    Ht = H.transpose(0,2,1)
    def apply(M,u):
        return (M@u.transpose(2,1,0)).transpose(2,1,0)
    def fit(r,valid,std):
        y = -np.log(r.clip(.06,1))
        p = y@np.linalg.pinv(B.T)
        for level in (.13,.06,.025,.01,.005):
            pred = p@B.T
            sd = std*np.exp(pred.clip(0,3))+level
            wt = valid / (sd**2 + ((pred-y)/2.8)**2)
            p = np.linalg.solve(B.T@(wt[...,None]*B)+1e-6*np.eye(5),((wt*y)@B)[...,None])[...,0]
        return clean(p)
    p = fit(mixed, ok, sigma)
    for penalty in (.12,.046,.016):
        # Winsorize residuals around registered predictions and fill gaps
        ref = apply(H,np.exp(-p@B.T))
        bound = 3.4*sigma + .006
        corrected = ref+np.clip(mixed-ref,-bound,bound)*ok
        # Wiener / Tikhonov deconvolution, estimate amplification by row norms
        L = np.linalg.solve(Ht@H+penalty*D.T@D,Ht)
        q = apply(L,corrected)
        p = fit(q,np.ones_like(ok),sigma*np.linalg.norm(L,axis=2).T)
    # Multichannel bilateral smoothing
    result = p.copy()
    norm = np.ones((h,w,1))
    ext = np.pad(p,((1,1),(1,1),(0,0)),mode="edge")
    for i,j in np.ndindex(3,3):
        if (i,j)==(1,1): continue
        v = ext[i:i+h,j:j+w]
        contrast = ((v-p)/[.061,.067,.065,.053,.054])**2
        weight = np.exp(-.34*contrast.sum(-1,keepdims=True)-.4*((i-1)**2+(j-1)**2))
        result += weight*v
        norm += weight
    return clean(result/norm)
