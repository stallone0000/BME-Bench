
from scipy.interpolate import BSpline


def design(age, count):
    knots = np.r_[np.full(3, -1.), np.linspace(-1., 1., count-2), np.ones(3)]
    return BSpline.design_matrix(age, knots, 3).toarray()


def centroids(cells):
    y = np.median(cells, axis=2)
    for _ in range(4):
        r = np.sum((cells-y[:, :, None])**2, axis=-1)
        w = (1+r/(4*np.median(r, axis=-1, keepdims=True)+1e-8))**-2
        y = np.einsum('ntm,ntmd->ntd', w, cells)/w.sum(-1)[..., None]
    return y


def expm(M):
    return torch.linalg.matrix_exp(torch.from_numpy(M)).numpy()


def fit(age, days, batch, cells, query, knots=11, alpha=.95):
    n, t, _, d = cells.shape
    y = centroids(cells)
    B = design(age, knots)
    p = batch.max()+1
    labels = (batch + np.arange(t)*p).ravel()
    plates = np.eye(t*p)[labels, p:]
    penalty = np.diff(np.eye(knots), n=2, axis=0)
    reg = np.kron(alpha*penalty.T@penalty + .025*np.eye(knots), np.eye(d))
    def law(S, coeff):
        A = np.zeros((len(S), d, d))
        A[:, 1:] = np.einsum('nk,kij->nji', S, coeff.reshape(knots, d, d-1))
        return A/np.maximum(1, np.linalg.norm(A, axis=(1,2))/1.8)[:, None, None]

    # Robust joint integral matching with smoothed coefficient functions.
    def integral(z):
        area = .5*(z[:, 1:]+z[:, :-1])*np.diff(days)[None, :, None]
        return np.concatenate([np.zeros_like(z[:, :1]), area.cumsum(1)], axis=1)

    def solve(z, target, w):
        F = (B[:, None, :, None]*z[:, :, None, :]).reshape(n*t, -1)
        Fw = F.T*w.ravel()
        return np.linalg.solve(Fw@F+reg, Fw@target[:, :, 1:].reshape(-1, d-1))

    def correct(err, w):
        shift = ((plates.T*w.ravel())@err.reshape(-1, d))/((plates.T@w.ravel())[:, None]+.04)
        return (plates@shift).reshape(n, t, d)

    def weights(err, cutoff):
        return 1/(1+(np.linalg.norm(err, axis=2)/cutoff)**4)

    obs = y.copy()
    diff = y - y[:, :1]
    obs -= correct(diff, weights(diff, 2.5))
    w = np.ones((n, t))
    for j in range(4):
        z = integral(obs)
        diff = obs - obs[:, :1]
        coef = solve(z, diff, w)
        err = diff - z@law(B, coef).swapaxes(1, 2)
        w = weights(err, .55 if j == 0 else .38)
        obs -= correct(err, w)

    # Smooth latent starts using all observations under the current flow.
    # Re-estimate plate effects and solve the time-integral residual system.
    x = obs[:, 0]
    for j in range(10):
        E = expm(law(B, coef)[:, None]*days[None, :, None, None])
        for _ in range(2):
            pred = (E@x[:, None, :, None])[..., 0]
            w = weights(obs-pred, max(.29, .53*.82**j))
            w /= w.max(axis=1, keepdims=True)+1e-15
            R = E.swapaxes(2, 3)*w[..., None, None]
            x = np.linalg.solve((R@E).sum(1)+1e-8*np.eye(d),
                                (R@obs[..., None]).sum(1))[..., 0]
            pred = (E@x[:, None, :, None])[..., 0]
            obs -= correct(obs-pred, w)
        # Remove constant nuisance level in each well. Use the residual
        # to update the integrated law with a stabilized mixture of paths.
        z = integral(pred)
        err = obs - pred
        def center(a):
            return a - ((a*w[..., None]).sum(1)/w.sum(1)[:, None])[:, None]
        v = z@law(B, coef).swapaxes(1, 2)
        step = solve(center(z), center(v+err), w)
        coef += .78*(step-coef)
    return law(design(query, knots), coef)


class Encoder(Dynamics):
    def encode(self, *args):
        return fit(*args)
