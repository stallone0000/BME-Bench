

def refine(wave, ids, slow, schedule):
    # A local linearization on the currently active fronts. For a fixed path the
    # Jacobian is exactly its accumulated regional transit vector.
    picks = wave.c['picks'][:, -len(ids):]
    for scale in schedule:
        t = wave.obs(slow, ids)
        eps = 1e-5
        J = np.stack([(wave.obs(slow+dv, ids)-t)/eps for dv in eps*np.eye(6)], axis=2)
        r = picks - t[:,:,None]
        if scale >= 10:
            # Eliminate the unknown average false-deflection shift, and
            # discount absolute times affected by the contact timing offset.
            y = r.mean(2)
            w = np.full_like(y,.65)
            y -= y.mean()
            prior = .7
        else:
            y, w = match(r, scale)
            prior = (scale/6)**2
        # Solve simultaneously for a local clock correction and six material
        # updates by taking the Schur complement of the clock block.
        S = w.sum(1) + prior
        v = (J*w[:,:,None]).sum(1)
        A = J.reshape(-1,6)
        H = A.T@(w.ravel()[:,None]*A) - v.T@(v/S[:,None])
        g = A.T@(w*y).ravel() - v.T@((w*y).sum(1)/S)
        step = np.linalg.solve(H+np.eye(6)*.1, g)
        slow = np.clip(slow + step, np.sqrt(.5), np.sqrt(10))
    return slow


def match(r, scale, classify=False):
    # Compare all plausible combinations across beats, marginalizing
    # ambiguous local picks. One or more beats can have no valid deflection.
    m,k,_ = r.shape
    candidates = r.reshape(m,-1)
    # Approximate prior based on the rank and isolation of each deflection.
    q = np.clip(.5+r.mean()/22,.15,.85)
    diff = np.abs(r[:,:,:,None]-r[:,:,None,:])+100*np.eye(3)
    proximity = np.minimum(diff.min(3),4.)
    rank = 3*np.array([q*q,2*q*(1-q),(1-q)**2])
    prior = rank * np.exp(-.5*((4.-proximity)/max(scale, .88))**2)
    for _ in range(3):
        d = (r[:,None] - candidates[:,:,None,None])/scale
        p = np.exp(-.5*d*d)*prior[:,None]
        z = p.sum(3) + .032*scale
        a = p/z[:,:,:,None]
        candidates = (a*r[:,None]).sum((2,3))/(a.sum((2,3))+(scale/6)**2)
    score = np.log(z).sum(2) - .5*(candidates/6)**2
    mass = np.exp(2*(score-score.max(1,keepdims=True)))
    mass /= mass.sum(1,keepdims=True)
    a = (mass[:,:,None,None]*a).sum(1)
    if classify:
        return np.where(a.max(2) >= .55,a.argmax(2),-1)
    w = a.sum(2)
    return (a*r).sum(2)/np.maximum(w,1e-12),w


def find_focus(wave, slow):
    c = wave.c
    times = wave.obs(slow, c['foci']).T
    probes = wave.obs(slow, c['probes'])
    r = c['picks'][:,1:] - probes[:,:,None]
    y,w = match(r, 1.4)
    offset = (y*w).sum(1)/(w.sum(1)+.05)
    dist = np.abs(times[:,:,None]+offset[None,:,None]-c['picks'][None,:,0,:]).min(2)
    return c['foci'][np.log1p((dist/2)**2).sum(1).argmin()]


def recover(wave):
    c = wave.c
    s = refine(wave,c['probes'],np.full(6,1.32),[12]*5+[5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55])
    f = find_focus(wave,s)
    s = refine(wave,np.r_[f,c['probes']],s,[1.4,1,.8,.7,.6,.55,.5,.5])
    residual = c["picks"] - wave.obs(s,np.r_[f,c["probes"]])[:,:,None]
    return f, 1/s**2, match(residual,.55,True)
