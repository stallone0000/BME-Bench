from scipy.linalg import svd, solve


def shape_space():
    t = np.arange(30)
    def gamma(d, a):
        return (t/d)**a * np.exp(a*(1-t/d))
    bank = np.array([gamma(d,a)-b*gamma(m,11)
                     for d in np.linspace(3.2,7.8,12)
                     for a in (4,6,8) for b in (.08,.35) for m in (13,16,19)])
    _, scale, basis = svd(bank,full_matrices=False)
    return basis[:9].T, .45*scale[:9]/len(bank)**.5


def project(y, prior, rank):
    # A task-null spatial subspace gives nuisance traces without a rest run.
    t = np.linspace(-1,1,len(y))
    poly = np.column_stack([t**j for j in range(3)])
    res = y-poly@np.linalg.lstsq(poly,y,rcond=None)[0]
    null = svd(prior,full_matrices=False)[2][rank:].T
    if null.shape[1] == 0:
        null = np.eye(y.shape[1])
    z = res@null
    keep = np.ones(len(y))
    for _ in range(3):
        u, s, vt = svd(keep[:,None]*z,full_matrices=False)
        count = min(5, int(np.sum(s > 1.58*np.median(s))))
        e = np.linalg.norm(z-(z@vt[:count].T)@vt[:count],axis=1)
        keep = (e < 2.25*np.median(e)).astype(float)
    basis = np.column_stack((poly,z@vt[:count].T))
    q = np.linalg.qr(keep[:,None]*basis)[0]
    def residual(a):
        b = keep[:,None]*a
        return b-q@(q.T@b)
    return residual


def estimate(data, train_betas):
    y, event = data['bold'], data['event']
    R, T, V = y.shape
    S, P = event.max()+1, data['parcel'].max()+1
    basis, spread = shape_space()
    h = np.zeros((R,P,30))
    spectrum = svd(train_betas, compute_uv=False)
    rank = max(1, int(np.sum(spectrum > .5*np.sqrt(len(train_betas)))))
    packs = []
    for p in range(P):
        col = data['parcel']==p
        runs = []
        for r in range(R):
            filt = project(y[r][:,col], train_betas[:,col], rank)
            target = filt(y[r][:,col])
            ids = event[r]
            lag = np.arange(T)[:,None]-data['onset'][r]
            L = np.where((lag>=0)&(lag<30),lag,30)
            # Basis responses to each event, with identical nuisance projection.
            Z = np.vstack([basis,np.zeros((1,basis.shape[1]))])[L]
            Z = filt(Z.reshape(T,-1)).reshape(Z.shape).transpose(2,0,1).copy()
            known = ids<0
            anchor = data['anchor'][-ids[known]-1][:,col]
            fixed = Z[:,:,known] @ anchor
            variable = Z[:,:,np.argsort(ids)[-S:]]
            # First pass uses calibration events alone.
            a = fixed.reshape(len(spread),-1)
            coef = solve(a@a.T+np.diag(4./spread**2),a@target.ravel(),assume_a='pos')
            h[r,p] = basis@coef
            runs.append((fixed, variable, target))
        packs.append((col,runs))
    return h, (packs,basis,spread,rank)
