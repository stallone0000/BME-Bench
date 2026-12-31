from scipy.linalg import solveh_banded
from scipy.ndimage import uniform_filter1d

S = np.array([1.,1.,1.25,.055,.055,.055,.065,.065,.065])


def clean_bus(enc):
    # Shared telemetry discontinuities vs genuine fast motion. Condition
    # each increment on its neighbours, remove surprises and recompute.
    h = np.diff(enc/S,axis=0)
    m = len(h)
    D = np.diff(np.eye(m),n=2,axis=0)
    weights = np.ones(m)/.02**2
    C = np.linalg.inv(D.T@D/.013**2+np.diag(weights))
    shock = np.zeros(m,bool)
    for _ in range(10):
        innovation = h-C@(weights[:,None]*h)
        leave = np.maximum(1-C.diagonal()*weights,1e-7)
        score = np.mean(innovation**2,axis=1)/leave**2/(.02**2+C.diagonal()/leave)
        score[shock] = 0
        j = score.argmax()
        if score[j] < 12:
            break
        shock[j] = True
        dw = weights[j]-1/.8**2
        C += np.outer(C[:,j],C[:,j])*(dw/(1-dw*C[j,j]))
        weights[j] -= dw
    clean = enc.copy()
    clean[1:] -= np.cumsum(innovation*shock[:,None]*S,axis=0)
    return clean, shock


def sync_wrist(px, clean, f, baseline):
    # Compare optical paths after suppressing per-track registration offsets.
    n = len(px)
    idx = [1,2,5,6,7,8]
    proj = stereo(clean,f,baseline)[:,:,idx]
    diff = proj[np.arange(7)[:,None]+np.arange(n)]-px[None,:,:,idx,:]
    center = np.nanmedian(diff,axis=1,keepdims=True)
    loss = np.log1p(np.square((diff-center)/2))
    return np.nansum(loss,axis=(1,2,3,4)).argmin()


def sync_tool(q, clean):
    # The pilot estimate may have wrong low-frequency calibration, so
    # compare changes over several frames. Allow linear cross-axis loading.
    n = len(q)
    dx = clean[np.arange(7)[:,None]+np.arange(n),6:]/S[6:]
    dq = q[:,6:]/S[6:]
    X = dx[:,7:]-dx[:,:-7]
    Y = dq[7:]-dq[:-7]-X
    Xt = X.swapaxes(-1,-2)
    M = np.linalg.solve(Xt@X+3*np.eye(3),Xt@Y)
    return (np.sum((Y-X@M)**2,axis=(1,2))+3*np.sum(M*M,axis=(1,2))).argmin()


def observe(px, q, f, baseline, sigma, it):
    n = len(q)
    eps = np.vstack([np.zeros(9),np.diag(1e-5*S)])
    trial = stereo(q[:,None]+eps,f,baseline)
    pred = trial[:,0]
    J = ((trial[:,1:]-pred[:,None])/1e-5).reshape(n,9,-1)
    y = px.copy()
    # Correspondence is independent for each camera.
    tips = y[:,:,3:5]
    costs = []
    for p in [pred[:,:,3:5],pred[:,:,4:2:-1]]:
        costs.append(np.nansum(np.log1p(np.sum((p-tips)**2,axis=-1)/9),axis=2))
    flip = costs[1]<costs[0]
    tips[flip] = tips[flip,::-1]
    r = np.nan_to_num(y-pred)
    d2 = np.sum(r*r,axis=-1)
    valid = np.isfinite(y[...,0])
    radius = max(3.8*sigma,12*.57**it)
    w = valid/(1+(d2/radius**2)**(1 if it<6 else 3))/sigma**2
    if it>=3:
        # A queued exposure gives coherent residuals at the wrong time.
        # Compare entire views, using neighbouring evidence within a burst.
        def cost(e):
            return np.sum(valid*np.minimum(np.sum(e*e,axis=-1)/sigma**2,22),axis=-1)
        base = cost(r)
        odds = np.zeros_like(base)
        for k in (1,2,3):
            delta = base[k:]-cost_shift(r[k:]+pred[k:]-pred[:-k],valid[k:],sigma)
            odds[k:] = np.maximum(odds[k:],delta+.8*uniform_filter1d(delta,3,axis=0))
        w[odds>24] *= .003
    JW = J*np.repeat(w.reshape(n,1,-1),2,axis=-1)
    return JW@J.swapaxes(1,2), (JW@r.reshape(n,-1,1))[...,0]


def cost_shift(e,valid,sigma):
    return np.sum(valid*np.minimum(np.sum(e*e,axis=-1)/sigma**2,22),axis=-1)


def fit(q, H, g, steps, slips, pilot, iteration):
    # Block band system for poses with a dense border for the inverse
    # transmission matrix. Eliminate the poses to solve the calibration.
    n = len(q)
    A = np.zeros((37,n,9))
    for k in range(9):
        A[k,:,:9-k] = H.diagonal(-k,axis1=1,axis2=2)
    A[0] += .02
    sd = np.array([.004,.004,.003,.0025,.0025,.0025,.0025,.005,.005])
    if pilot:
        sd = sd*max(2,10-iteration*2)
    c = np.array([1.,-4.,6.,-4.,1.])
    curv = np.diff(q/S,4,axis=0)/sd**2
    for i in range(5):
        g[i:i+n-4] -= c[i]*curv
        for j in range(i,5):
            A[9*(j-i),i:i+n-4] += c[i]*c[j]/sd**2
    w = 1/np.where(slips,.12,.018)**2
    if pilot:
        w[:,6:] = 1/.18**2
    error = np.diff(q/S,axis=0)-steps
    g[:-1] += w*error
    g[1:] -= w*error
    A[0,:-1] += w
    A[0,1:] += w
    A[9,:-1] -= w
    band = A.reshape(37,-1)
    if pilot:
        return q+S*solveh_banded(band,g.ravel(),lower=True).reshape(n,9)
    B = np.zeros((n,9,9))
    X = steps[:,6:]
    V = np.eye(9)/.08**2
    h = np.zeros(9)
    for j in range(3):
        sl = slice(3*j,3*j+3)
        wx = w[:,6+j,None]*X
        B[:-1,6+j,sl] += wx
        B[1:,6+j,sl] -= wx
        V[sl,sl] += X.T@wx
        h[sl] = wx.T@error[:,6+j]
    B = B.reshape(-1,9)
    u = solveh_banded(band,np.column_stack([g.ravel(),B]),lower=True)
    m = np.linalg.solve(V-B.T@u[:,1:],h-B.T@u[:,0])
    return q+S*(u[:,0]-u[:,1:]@m).reshape(n,9)


def reconstruct(pixels,enc,f,baseline,sigma):
    n = len(pixels)
    clean, shock = clean_bus(enc)
    start = sync_wrist(pixels,clean,f,baseline)
    q = clean[start:start+n].copy()
    steps = np.diff(q/S,axis=0)
    slips = np.repeat(shock[start:start+n-1,None],9,axis=1)
    for it in range(12):
        if it == 5:
            tool = sync_tool(q,clean)
            steps[:,6:] = np.diff(clean[tool:tool+n,6:]/S[6:],axis=0)
            slips[:,6:] = shock[tool:tool+n-1,None]
        H,g = observe(pixels,q,f,baseline,sigma,it)
        q = fit(q,H,g,steps,slips,it<5,it)
        q[:,7:] = np.clip(q[:,7:],0,.8)
    q[:,:3] = np.clip(q[:,:3],[-40,-40,50],[40,40,125])
    q[:,3:6] /= np.maximum(1,np.linalg.norm(q[:,3:6],axis=1,keepdims=True)/2.49999999)
    q[:,6] = np.clip(q[:,6],-1.2,1.2)
    return q
