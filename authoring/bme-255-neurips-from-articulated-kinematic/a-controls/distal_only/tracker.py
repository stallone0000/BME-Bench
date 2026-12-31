from scipy.linalg import solveh_banded
from threadpoolctl import threadpool_limits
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
    # Estimate time and registration together. Use robust packet centres
    # from wrist markers, with projection derivatives for a rotating offset.
    d = np.ma.median(np.ma.masked_invalid(diff),axis=3).filled(np.nan)
    mask = np.isfinite(d[...,0])
    d = np.nan_to_num(d)
    R = Rotation.from_rotvec(clean[:,3:6]).as_matrix()
    G = np.concatenate((np.broadcast_to(np.eye(3),R.shape),R-R[0]),axis=2)
    Z = np.maximum(clean[:,2],30)
    uv = (stereo(clean,f,baseline)[:,:,1]-[320.,240.])/f
    J = (G[:,None,:2,:]-uv[...,None]*G[:,None,2:3,:])*(f/Z)[:,None,None,None]
    J = J[np.arange(7)[:,None]+np.arange(n)]
    w = mask.copy()
    for width in (6.,3.,2.,2.):
        jt = (J*w[...,None,None]).reshape(7,-1,6).transpose(0,2,1)
        a = jt@J.reshape(7,-1,6) + np.diag([1.,1.,1.,.08,.08,.08])
        h = np.linalg.solve(a,jt@d.reshape(7,-1,1))
        err = d - (J.reshape(7,-1,6)@h).reshape(d.shape)
        loss = np.sum(err*err,axis=-1)/width**2
        w = mask/(1+loss)
    # A delayed camera pulls the clock estimate toward an earlier
    # sample. Compare clock hypotheses allowing one stale head per time.
    projected = proj[np.arange(7)[:,None]+np.arange(n),:,0] - (J.reshape(7,-1,6)@h).reshape(d.shape)
    base = mask*np.log1p(loss)
    best = np.zeros_like(base)
    for k in (1,2,3):
        alt = err[:,k:] + projected[:,:-k] - projected[:,k:]
        change = mask[:,k:]*(np.log1p(np.sum(alt*alt,axis=-1)/4)+.55)-base[:,k:]
        best[:,k:] = np.minimum(best[:,k:], uniform_filter1d(change,5,axis=1))
    return (base.sum(axis=2)+best.min(axis=2)).sum(axis=1).argmin()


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
    # Each head is a separate packet. Reassociate a stale packet with
    # its exposure pose when neighbouring packets also support a delay.
    valid = np.isfinite(y[...,0])
    t,cam = np.indices((n,2))
    if it >= 3:
        costs = []
        for k in range(4):
            e = np.nan_to_num(y-pred[np.maximum(t-k,0),cam])
            # Profile translation out of the shape residual for each delay.
            mu = (e/(1+np.sum(e**2,axis=-1,keepdims=True)/64)).sum(axis=2)
            den = (valid/(1+np.sum(e**2,axis=-1)/64)).sum(axis=2)
            mu /= (den+.16)[...,None]
            v = np.sum((e-mu[:,:,None])**2,axis=-1)/sigma**2
            loss = np.sum(valid*np.minimum(v,18),axis=-1)
            loss += np.minimum(np.sum(mu**2,axis=-1)/2,24)
            loss[:k] = 120
            costs.append(loss+1.6*uniform_filter1d(loss,5,axis=0)+(11 if k else 0))
        t = np.maximum(t-np.argmin(costs,axis=0),0)
    r = np.nan_to_num(y-pred[t,cam])
    radius = max(4*sigma,14*.62**it)
    mu = np.zeros_like(r[:,:,:1])
    for _ in range(2):
        d2 = np.sum((r-mu)**2,axis=-1)
        w = valid/(1+(d2/radius**2)**(1 if it<6 else 3))/sigma**2
        mu = np.sum(w[...,None]*r,axis=2,keepdims=True)/(w.sum(axis=2)[:,:,None,None]+.18)
    # Integrate out the common image shift. Large packet residuals have
    # higher variance but still contain reliable relative geometry.
    prec = .7/(1+np.sum(mu[:,:,0]**2,axis=-1)/18)
    if it < 2:
        prec *= 6
    inv = 1/(prec+w.sum(axis=2))
    D = J.reshape(n,9,2,9,2).transpose(0,2,3,4,1)[t,cam]
    WD = w[...,None,None]*D
    U = WD.sum(axis=2)
    H = WD.reshape(n,2,18,9).swapaxes(-1,-2)@D.reshape(n,2,18,9)
    H -= inv[...,None,None]*(U.swapaxes(-1,-2)@U)
    residual = r - (inv[...,None]*np.sum(w[...,None]*r,axis=2))[:,:,None]
    g = (WD.reshape(n,2,18,9).swapaxes(-1,-2)@residual.reshape(n,2,18,1))[...,0]
    info = np.zeros((n,9,9))
    rhs = np.zeros((n,9))
    np.add.at(info,t,H)
    np.add.at(rhs,t,g)
    return info,rhs


def fit(q, H, g, steps, slips, pilot, iteration, profile=False):
    # Block band system for poses with a dense border for the inverse
    # transmission matrix. Eliminate the poses to solve the calibration.
    n = len(q)
    g = g.copy()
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
        w[:,6:] = 1/.32**2
    error = np.diff(q/S,axis=0)-steps
    g[:-1] += w*error
    g[1:] -= w*error
    A[0,:-1] += w
    A[0,1:] += w
    A[9,:-1] -= w
    band = A.reshape(37,-1)
    # Position increments use a single rigid lever shared across XYZ.
    # Distal increments use an inverse transmission and wrist bend terms.
    count = 3 if pilot else 21
    B = np.zeros((n,9,count))
    V = np.diag([1/4.5**2]*3+[1/.095**2]*(count-3))
    h = np.zeros(count)
    R = Rotation.from_rotvec(q[:,3:6]).as_matrix()
    lever = -np.diff(R,axis=0)/S[None,:3,None]
    cable = np.column_stack([steps[:,6:],np.zeros_like(steps[:,3:6])])
    def cross(k,sl,X):
        wx = w[:,k,None]*X
        B[:-1,k,sl] += wx
        B[1:,k,sl] -= wx
        V[sl,sl] += X.T@wx
        h[sl] += wx.T@error[:,k]
    for j in range(3):
        cross(j,slice(3),lever[:,j])
        if not pilot:
            cross(6+j,slice(3+6*j,9+6*j),cable)
    B = B.reshape(-1,count)
    u = solveh_banded(band,np.column_stack([g.ravel(),B]),lower=True)
    m = np.linalg.solve(V-B.T@u[:,1:],h-B.T@u[:,0])
    delta = u[:,0]-u[:,1:]@m
    if profile:
        # Twice the minimized negative log posterior up to terms that
        # are constant over the clock hypotheses.
        return np.sum(w*error**2)-g.ravel()@delta-h@m
    return q+S*delta.reshape(n,9)


@threadpool_limits.wrap(limits=1, user_api="blas")
def reconstruct(pixels,enc,f,baseline,sigma):
    n = len(pixels)
    clean, shock = clean_bus(enc)
    start = sync_wrist(pixels,clean,f,baseline)
    q = clean[start:start+n].copy()
    steps = np.diff(q/S,axis=0)
    slips = np.repeat(shock[start:start+n-1,None],9,axis=1)
    for it in range(10):
        H,g = observe(pixels,q,f,baseline,sigma,it)
        if it == 5:
            # Profile the full stereo fit, including wrist corrections
            # and calibration, at each distal clock.
            def select(tool):
                steps[:,6:] = np.diff(clean[tool:tool+n,6:]/S[6:],axis=0)
                slips[:,6:] = shock[tool:tool+n-1,None]
            costs = []
            for tool in range(7):
                select(tool)
                costs.append(fit(q,H,g,steps,slips,False,it,profile=True))
            select(np.argmin(costs))
        q = fit(q,H,g,steps,slips,it<5,it)
        q[:,7:] = np.clip(q[:,7:],0,.8)
    q[:,:3] = np.clip(q[:,:3],[-40,-40,50],[40,40,125])
    q[:,3:6] /= np.maximum(1,np.linalg.norm(q[:,3:6],axis=1,keepdims=True)/2.49999999)
    q[:,6] = np.clip(q[:,6],-1.2,1.2)
    return q
