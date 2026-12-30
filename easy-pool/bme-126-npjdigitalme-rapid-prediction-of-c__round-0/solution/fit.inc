

def refine(wave, ids, slow, schedule, free_shift=False):
    # A local linearization on the currently active fronts. For a fixed path the
    # Jacobian is exactly its accumulated regional transit vector.
    picks = wave.c['picks'][:, -len(ids):]
    polarity = None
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
            if free_shift:
                # Project out the global intercept from the design too.
                J -= J.mean(axis=(0,1))
            prior = .7
        else:
            if polarity is None:
                polarity = np.clip(.5 + r.mean()/22, .16, .84)
            y, w = match(r, scale, polarity)
            prior = (scale/6)**2
        # Solve simultaneously for a local clock correction and six material
        # updates by taking the Schur complement of the clock block.
        S = w.sum(1) + prior
        v = (J*w[:,:,None]).sum(1)
        A = J.reshape(-1,6)
        rhs = np.column_stack((v,(w*y).sum(1)))
        if scale <= .9:
            K = np.diag(w.sum(1)) + prior*wave.precision
            correction = np.linalg.solve(K, rhs)
        else:
            correction = rhs/S[:,None]
        H = A.T@(w.ravel()[:,None]*A) - v.T@correction[:,:6]
        g = A.T@(w*y).ravel() - v.T@correction[:,6]
        if len(ids) == 3 and scale <= .9:
            # Regularize poorly observed fast tissue. A weak contrast
            # penalty is applied only to the final joint inverse problem.
            d = slow**-2
            slope = 2*d/slow
            # Estimate jitter from within-contact differences, which cancel drift.
            i, j = np.triu_indices(len(ids), 1)
            keep = (w[:, i]*w[:, j]) > .8
            diff = np.abs(y[:, i] - y[:, j])[keep]
            noise = np.clip(np.median(diff)/.954, .35, .65) if diff.size else scale
            lam = (noise/.21)**2
            H += np.diag(lam*slope**2)
            g += lam*slope*(d-d.mean())
        step = np.linalg.solve(H+np.eye(6)*.1, g)
        slow = np.clip(slow + step, np.sqrt(.5), np.sqrt(10))
    return slow


def match(r, scale, polarity, mode="estimate"):
    # Integrate out shared contact bias. For each possible local deflection,
    # the other two candidates must be plausible nuisance peaks. Include the
    # all-false alternative to cover missed detections.
    grid = np.arange(-24.,24.01, (.22 if scale <= .42 else max(.45,scale*.65)))
    delta = r[:,None]-grid[None,:,None,None]
    mag = np.abs(delta)
    soft = .24 if scale <= .42 else max(.65,scale)
    clutter = np.where(delta>0,polarity,1-polarity)/23
    clash = np.maximum(4-mag,mag-27).clip(min=0)
    clutter *= .003+.997*np.exp(-.5*(clash/soft)**2)
    signal = .87*np.exp(-.5*(delta/scale)**2)/(2.5066*scale)
    ratio = signal/clutter
    z = .13+ratio.sum(3)
    p = np.prod(z*clutter.prod(3),axis=2)*np.exp(-.5*(grid/5.6)**2)
    if mode == "score":
        return np.log(p.sum(1)).sum()
    p /= p.sum(1,keepdims=True)
    a = (p[:,:,None,None]*ratio/z[:,:,:,None]).sum(1)
    if mode == "labels":
        return np.where(a.max(2) >= .52, a.argmax(2), -1)
    if scale <= .42:
        # Offsets close to a clutter support boundary constrain timing too.
        target = delta - np.sign(delta)*np.clip(mag,4,27)
        edge = p[:,:,None,None]*(1-ratio/z[:,:,:,None])*(clash > 0)
        edge *= (scale/soft)**2
        w = a.sum(2)+edge.sum((1,3))
        total = (a*r).sum(2)+(edge*(grid[None,:,None,None]+target)).sum((1,3))
        return total/np.maximum(w,1e-12),w
    w = a.sum(2)
    return (a*r).sum(2)/np.maximum(w,1e-12),w


def find_focus(wave, slow):
    c = wave.c
    times = wave.obs(slow, c['foci']).T
    probes = wave.obs(slow, c['probes'])
    r = c['picks'][:,1:] - probes[:,:,None]
    y,w = match(r, 1.4, np.clip(.5+r.mean()/22,.16,.84))
    offset = (y*w).sum(1)/(w.sum(1)+.05)
    dist = np.abs(times[:,:,None]+offset[None,:,None]-c['picks'][None,:,0,:]).min(2)
    return c['foci'][np.log1p((dist/2)**2).sum(1).argmin()]


def recover(wave):
    c = wave.c
    # Smooth registration drift plus independent contact noise.
    points = wave.c['xyz'][wave.c['contacts']]
    dist2 = ((points[:, None] - points)**2).sum(2)
    wave.precision = np.linalg.inv(.7*np.exp(-dist2/200) + .3*np.eye(len(points)))

    def evidence(u, sites):
        r = c['picks'][:, -len(sites):] - wave.obs(u,sites)[:,:,None]
        return match(r,.55,np.clip(.5+r.mean()/22,.16,.84),"score")

    # Probe-only calibration with two treatments of the mean timing shift.
    schedule = [12]*5 + [5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55]
    probes = c['probes']
    starts = [refine(wave,probes,np.full(6,1.32),schedule,free)
              for free in (False, True)]
    s = max(starts, key=lambda u: evidence(u, probes))
    f = find_focus(wave,s)
    ids = np.r_[f,c['probes']]
    # A poor probe-only solution can persist when an entire territory
    # is assigned to clutter. Independently initialize from all beats.
    warm = refine(wave,ids,s,[2,1.5,1.1,.9,.7,.6])
    cold = refine(wave,ids,np.ones(6),[12]*5+[4,3,2.5,2,1.5,1.1,.9,.7,.6])

    s = refine(wave,ids,max([warm,cold], key=lambda u: evidence(u, ids)),[.55,.5,.5,.44,.44,.42,.42,.42])
    residual = c["picks"] - wave.obs(s,ids)[:,:,None]
    labels = match(residual, .55, np.clip(.5+residual.mean()/22,.16,.84), "labels")
    return f, 1/s**2, labels
