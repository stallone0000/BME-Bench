#!/bin/bash
set -eu
cd /workspace
sed -i '/^# Editable encoder below/,$d' lib/model.py
cat >> lib/model.py <<'PY'
# Editable encoder below
def norm(v):
    return np.linalg.norm(v, axis=-1)


def location(cells):
    v = np.median(cells, axis=2)
    for _ in range(3):
        r = norm(cells-v[:, :, None])
        scale = 1.75*np.median(r, axis=2, keepdims=True) + .01
        w = 1/(1+(r/scale)**6)
        v = np.einsum("ijk,ijkl->ijl", w, cells)/w.sum(2)[..., None]
    return v


def plate_update(err, design, scale):
    # Shared additive calibration residual within a visit, with a clean anchor.
    r = norm(err)
    w = np.minimum(1, (scale/(r+1e-9))**2)
    return (design.T @ (err*w[..., None]).reshape(-1, 5) /
            ((design.T @ w.ravel())[:, None]+.1))


def features(s, c, h):
    return np.stack([np.ones_like(s), s, np.tanh((s-c)/h), s*s-.33], axis=1)


def regression(F, z, y, w):
    X = (F[:, :, None]*z[:, None]).reshape(len(F), -1)
    Xw = X.T*w
    ridge = np.repeat([.1, 1.6, .25, 11.], 5)
    coef = np.linalg.solve(Xw @ X + np.diag(ridge), Xw @ y)
    return y-X@coef, coef.reshape(4, 5, 4)


def initialise(s, obs, design):
    # Profile a shared transition against all rate channels at once.
    y = obs - obs[:, :1]
    b = plate_update(y, design, 2.)
    adj = obs - (design@b).reshape(obs.shape)
    z = (adj[:, 0]+adj[:, -1])*.5
    v = (adj[:, -1, 1:]-adj[:, 0, 1:])*.5
    w = np.minimum(1., 1.6/(norm(v)+.001))**2
    best = np.inf
    for c in np.linspace(-.5, .5, 11):
        for h in (.08, .24):
            F = features(s, c, h)
            e, a = regression(F, z, v, w)
            ww = np.minimum(1, (.25/(norm(e)+1e-8))**2)
            e, a = regression(F, z, v, ww*w)
            cost = np.log1p((norm(e)/.22)**2).sum()
            if cost < best:
                best, choice = cost, (c, h, a, b)
    return choice


def operators(F, coef):
    A = np.zeros((len(F), 5, 5))
    A[:, 1:] = (F @ coef.reshape(4, 20)).reshape(-1, 5, 4).transpose(0, 2, 1)
    return A / np.maximum(1., np.linalg.norm(A, axis=(1,2))/1.75)[:, None, None]


def flow(M):
    # Scaling and squaring on the small, norm-bounded matrices.
    B = M*.25
    E = np.eye(5)
    for j in range(8, 0, -1):
        E = np.eye(5) + (B @ E)/j
    E = E @ E
    return E @ E


def apply(M, v):
    return (M @ v[..., None])[..., 0]


class Encoder(Dynamics):
    def encode(self, age, days, batch, cells, query):
        y = location(cells)
        n, visits, d = y.shape
        p = int(batch.max()+1)
        D = np.eye(p*visits)[(batch+p*np.arange(visits)).ravel(), p:]
        c, h, coef, b = initialise(age, y, D)
        x = y[:, 0]
        dt = days[None, :, None, None]
        ridge = np.repeat([.05, .7, .16, 6.], d)
        for it in range(14):
            F = features(age, c, h)
            A = operators(F, coef)
            H = flow(dt*A[:, None]*.5)
            E = H @ H
            gate = max(.285, .72*(.81**it))
            for loop in range(2):
                u = y - (D @ b).reshape(y.shape)
                residual = u-apply(E, x[:, None])
                w = 1/(1+(norm(residual)/gate)**4)
                # A shifted aliquot can corrupt the starting observation too.
                w /= w.max(1, keepdims=True)+1e-10
                R = E.swapaxes(-1,-2)*w[:, :, None, None]
                x = np.linalg.solve((R@E).sum(1)+np.eye(d)*1e-7,
                                    apply(R, u).sum(1)[..., None])[..., 0]
                rem = u-apply(E, x[:, None])
                b += plate_update(rem, D, gate)
            # Local linear least squares on the exponential tangent, removing
            # the time-constant nuisance component in each microculture.
            tc = days - (w @ days / w.sum(1))[:, None]
            state = apply(H, x[:, None])
            Z = (tc[..., None]*state).reshape(-1, d)
            X = (F[:, None, :, None]*Z.reshape(n, visits, 1, d)).reshape(-1, 20)
            tangent = H.swapaxes(-1,-2) @ rem[..., None]
            target = tangent[:, :, 1:, 0].reshape(-1, 4)
            Xw = X.T*w.ravel()
            delta = np.linalg.solve(Xw@X+np.diag(ridge),
                                    Xw@target-ridge[:, None]*coef.reshape(20, 4))
            coef += .74*delta.reshape(4, d, 4)
            # Refine position and log-width jointly over all outputs.
            phase = F[:, 2]
            J = -(1-phase**2)[:, None]*np.stack([np.ones(n), age-c], axis=1)/h
            G = J.repeat(visits, axis=0)[:, :, None]*(Z@coef[2])[:, None, :]
            Jflat = G.transpose(0, 2, 1).reshape(-1, 2)
            Jw = Jflat.T*w.ravel().repeat(4)
            step = np.linalg.solve(Jw@Jflat+np.diag([.3, .12]), Jw@target.ravel())
            c = np.clip(c+.84*np.clip(step[0], -.05, .05), -.8, .8)
            h = np.clip(h*np.exp(.95*np.clip(step[1], -.32, .32)), .035, .6)
        return operators(features(query, c, h), coef)
PY
