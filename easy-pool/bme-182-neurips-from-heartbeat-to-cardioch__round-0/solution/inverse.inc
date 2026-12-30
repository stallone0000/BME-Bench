
    def recover(self, location, uncertainty, study):
        return smooth(self, location, uncertainty, study)


import numpy as np
import phantom as p


def dynamics(study):
    rho = study['rho']
    precision = np.kron(np.linalg.inv(study['cov']), np.eye(5))
    a = 1/(1-rho*rho)
    diag = np.r_[1., a]+np.r_[rho*rho*a, 0.]
    return diag[:, None, None]*precision, (-rho*a)[:, None, None]*precision


def chain_solve(main, link, rhs):
    # Block elimination with symmetric backward covariance recursion.
    inv = np.empty_like(main)
    f = np.empty_like(link)
    inv[0] = np.linalg.inv(main[0])
    for i in range(len(link)):
        f[i] = inv[i]@link[i]
        inv[i+1] = np.linalg.inv(main[i+1]-link[i]@f[i])
        rhs[i+1] -= f[i].T@rhs[i]
    x = (inv@rhs[..., None])[..., 0]
    for i in range(len(link)-1, -1, -1):
        x[i] -= f[i]@x[i+1]
        inv[i] += f[i]@inv[i+1]@f[i].T
    return x, inv


def observation_matrix():
    return (np.eye(5)[:4, :, None]*p.H[:, None, None, :]).reshape(48, 25)


def tracking(model, state, s, correction, refresh):
    x = state.reshape(-1, 5, 5)
    f = p.fields(x)
    raw = (f-f[:, 1:2])[..., [0, 0, 1]]
    if refresh:
        lag, _ = p.encode(model, p.voltage(f, s))
        correction = lag-raw
    lag = raw+correction
    # Differentiate the calibrated readout locally under translation of
    # the detail bands. Re-evaluate the actual finite-window lag on refresh.
    eps = .0001
    basis_shift = p.fields(np.eye(25).reshape(25, 5, 5))
    dl = (basis_shift-basis_shift[:, 1:2])[..., [0, 0, 1]]
    angle = lag[:, None]+np.concatenate([np.zeros_like(dl[:1]), eps*dl])[None]
    arg = angle[..., None]*model.delay_freqs.numpy()
    ph = np.concatenate([np.sin(arg), np.cos(arg)], axis=-1)
    test = x[:, None]+eps*np.vstack([np.zeros(25), np.eye(25)]).reshape(1, 26, 5, 5)
    expanded = {k: s[k].repeat(26, axis=0) for k in ('beam', 'frame', 'vertex')}
    expanded['radii'] = s['radii']
    val = p.tracks(test.reshape(-1, 5, 5), ph.reshape(-1, 12, 3, 16),
                   expanded).reshape(len(x), 26, -1)
    return val[:, 0], (val[:, 1:]-val[:, :1]).swapaxes(-1, -2)/eps, correction


def tag_terms(state, val, jac, s, it):
    noise, bias = s['noise'], s['bias']
    b = len(state)
    r = (s['tags']-val).reshape(b, 8, 8)
    j = jac.reshape(b, 8, 8, 25)
    offset = np.median(r, axis=-1, keepdims=True)
    for _ in range(3):
        z = (r-offset)/noise
        good = 1/(1+.11*noise/3.8*np.exp(np.minimum(.49*z**2, 28)))
        w = good/noise**2+(1-good)/3.8**2
        if it < 2:
            w = 1/noise**2/np.maximum(1., abs(z)/2.)
        mass = w.sum(-1, keepdims=True)+1/bias**2
        offset = (w*r).sum(-1, keepdims=True)/mass
    # Schur complement for the track intercepts.
    wj = w[..., None]*j
    wj -= (w/mass)[..., None]*wj.sum(2, keepdims=True)
    wt = wj.reshape(b, 64, 25).swapaxes(1, 2)
    normal = wt@jac
    return normal, (wt@r.reshape(b, 64, 1))[..., 0]+(normal@state[..., None])[..., 0]


def smooth(model, location, uncertainty, s):
    b = len(location)
    scale = p.SCALE[:4]
    y = (location/scale).reshape(b, 48)
    std = np.maximum(uncertainty/scale, .012).reshape(b, 48)
    h = observation_matrix()
    prior, link = dynamics(s)
    state = np.zeros((b, 25))
    correction = 0.
    shift = np.array([0., 0., -.20, -.20])/scale
    slip_var = np.array([5., 10., .29, .32])**2/scale**2
    effective = y
    for it in range(12):
        r = y-state@h.T
        if it < 5:
            spread = np.sqrt(std**2+[.48, .25, .13, .065, .035][it]**2)
            scale_r = np.sqrt(np.mean((r/spread).reshape(b, 12, 4)**2, -1))
            w = (1/(1+(scale_r/2.)**2)).repeat(4, 1)/spread**2
        else:
            # Remove the current contact from the Gaussian approximation
            # before comparing clean and displaced-contact hypotheses.
            h4 = h.reshape(12, 4, 25)
            local = (h4 @ cov[:, None]) @ h4.swapaxes(1, 2)
            cavity = np.linalg.inv(np.eye(4)-local*w.reshape(b, 12, 1, 4))
            mean = (cavity@(effective-state@h.T).reshape(b, 12, 4, 1))[..., 0]
            err = mean+(y-effective).reshape(b, 12, 4)
            clean = cavity@local+np.eye(4)*(std**2).reshape(b, 12, 1, 4)
            bad = clean+np.diag(slip_var)

            def deviance(v, e):
                return (np.linalg.slogdet(v)[1]+
                        (np.linalg.solve(v, e[..., None])[..., 0]*e).sum(-1))

            odds = .5*(deviance(bad, err-shift)-deviance(clean, err))+1.3
            good = 1/(1+np.exp(-np.clip(odds, -28, 28)))
            # Discount ambiguity between alternatives, without
            # counting a weakly classified lead at its full precision.
            q = good.repeat(4, axis=1)
            wb = (1-q)/(std**2+np.tile(slip_var, 12))
            w = q**3/std**2+wb
            effective = y-(wb/w)*np.tile(shift, 12)
        ht = h.T*w[:, None]
        main = prior+ht@h
        rhs = (ht@effective[..., None])[..., 0]
        if it >= 2:
            val, jac, correction = tracking(model, state, s, correction, it in (2, 5, 9, 11))
            mat, vec = tag_terms(state, val, jac, s, it-2)
            main += mat
            rhs += vec
        state, cov = chain_solve(main, link, rhs)
    return state.reshape(b, 5, 5)
