from pathlib import Path
import sys
s=Path(sys.argv[1]+'/solution/encoder.inc').read_text()
i=s.index('def predict_clean')
j=s.index('def synchronize')
s=s[:i]+'''def predict_clean(model,frame,forecast,rows,fixed):
    """Gaussian spatial predictor from synchronous channels and cap prior.

    Estimate activity shared at each spatial scale. The calibration fit is
    independent of the expensive categorical pass, which runs once on
    all aligned leads. Use per-channel gain predictions in both passes.
    """
    sub = subset(frame,fixed)
    anchors = rows[fixed]
    ix = rows[~fixed]
    atoms = frame['book'] @ ((frame['kernels']+np.eye(6))*.5).transpose(0,2,1)
    ancestry = [np.arange(90)]
    for p in model.parents[:0:-1]:
        ancestry.insert(0,p[ancestry[0]])
    spatial = np.zeros((90,90))
    for x,a in zip(ancestry,atoms):
        spatial += np.var(a,axis=0).mean()*(x[:,None]==x)
    pickup = np.exp(forecast).sum((1,2,3,4))
    mu = atoms.mean(1).sum(0)+np.einsum('i,ijk->jk',pickup,frame['field'])
    noise = np.mean(frame['sigma']**2,axis=1)+5.
    # Predict from the synchronous leads after robust removal of monitor
    # contributions using the out-of-band measurements and contact history.
    m = mu[~fixed].copy()
    var = np.diag(spatial)[ix]+noise[~fixed]
    if len(anchors):
        z,H,N = demix(sub)
        h = H[6:]
        g = model.gain[anchors]
        age = model.age[anchors]
        rho = .91**age
        V = rho[:,None,None]*model.var[anchors]+(1-rho+.0025*age)[:,None,None]*np.eye(3)
        gain = V @ h.T @ np.linalg.inv(h @ V @ h.T+N[:,6:,6:])
        g = rho[:,None]*g
        g += (gain @ (z[:,6:]-g@h.T)[:,:,None])[:,:,0]
        residual = z[:,:6]-g@H[:6].T-mu[fixed]
        v = (H[:6] @ (V-gain@h@V) @ H[:6].T).trace(axis1=1,axis2=2)/6
        cross = spatial[np.ix_(ix,anchors)]
        weight = cross @ np.linalg.inv(spatial[np.ix_(anchors,anchors)]+np.diag(v+noise[fixed]))
        m += weight@residual
        var -= (cross*weight).sum(1)
    return m,var[:,None,None]*np.eye(6)


'''+s[j:]
Path('a-controls/strong_competent_baseline/encoder.inc').write_text(s)
