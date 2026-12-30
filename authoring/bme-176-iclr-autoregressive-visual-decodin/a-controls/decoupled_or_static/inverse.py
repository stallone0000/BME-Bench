
def infer(p):
    # First remove the common-mode estimate using the reference prior.
    # Then lock the display to the monitor sign, leaving association and
    # continuous posterior integration to the full decoder.
    r = p['seen']
    factors = [terms(p,i) for i in range(r)]
    inv = np.linalg.inv(np.eye(4)+sum(f[3] for f in factors))
    h = sum(f[4] for f in factors)
    center = h @ inv
    for _ in range(2):
        center = (h-sum(softmax(f[6]-center@f[5].T,axis=1)@f[5] for f in factors))@inv
    phase = np.where(p['diode']-p['mixing']@center.T>=0,1.,-1.)
    phase[0] = 1.
    for i in range(1,r):
        if np.all(p["flip"][i-1]==0):
            phase[i] = phase[i-1]
        elif np.all(p["flip"][i-1]==1):
            phase[i] = -phase[i-1]
    raw = proposal(p,factors)
    for i,(_,_,score) in enumerate(raw):
        score[phase[i]==1,30:] = -np.inf
        score[phase[i]==-1,:30] = -np.inf
    paths,prior = candidates(p,raw)
    ll,mean = integrate(factors,paths,prior)
    mass = softmax(ll,axis=1)
    indicator = np.eye(6)[PAIR[paths%30,0]]
    P = np.einsum('nk,nkrj->nrj',mass,indicator)
    M = np.einsum('nk,nkj,nkd->njd',mass,indicator[:,:,0],mean)
    M /= np.maximum(P[:,0,:,None],1.e-50)
    support = p['initial'] > 0
    for i in range(r):
        if i:
            support = (p['transition'][i-1,support] > 0).any(axis=0)
        P[:,i] = .96*P[:,i] + .04*support/support.sum()
    for i in range(r,6):
        P = np.concatenate((P,(P[:,-1] @ p['transition'][i-1])[:,None]),axis=1)
    return P,M.clip(-12,12)
