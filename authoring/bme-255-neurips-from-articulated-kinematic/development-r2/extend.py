from pathlib import Path
p=Path('solution/tracker.py')
s=Path('../../easy-pool/'+Path.cwd().name+'__round-1/solution/tracker.py').read_text()
s=s[:s.index('    center = np.nanmedian')] + '''    # Estimate time and registration together. Use robust packet centres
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
    return np.sum(mask*np.log1p(loss),axis=(1,2)).argmin()


''' + s[s.index('def observe'):]
s=s[:s.index('    if it >= 3:')] + '''    if it >= 3:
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


''' + s[s.index('def fit'):]
s=s[:s.index('    if pilot:\n        return')] + '''    # Position increments use a single rigid lever shared across XYZ.
    # Distal increments use an inverse transmission and wrist bend terms.
    count = 3 if pilot else 21
    B = np.zeros((n,9,count))
    V = np.diag([1/4.5**2]*3+[1/.095**2]*(count-3))
    h = np.zeros(count)
    R = Rotation.from_rotvec(q[:,3:6]).as_matrix()
    lever = -np.diff(R,axis=0)/S[None,:3,None]
    cable = np.column_stack([steps[:,6:],steps[:,3:6]*S[3]/S[6]])
    for j in range(3):
        def cross(k,sl,X):
            wx = w[:,k,None]*X
            B[:-1,k,sl] += wx
            B[1:,k,sl] -= wx
            V[sl,sl] += X.T@wx
            h[sl] = wx.T@error[:,k]
        cross(j,slice(3),lever[:,j])
        if not pilot:
            cross(6+j,slice(3+6*j,9+6*j),cable)
    B = B.reshape(-1,count)
''' + s[s.index('    u = solveh_banded'):]
p.write_text(s)
