    def restore(self, u, span, low, A, reference, points):
        if span == 0.0:
            return np.zeros_like(u)
        from model_utils import observable_modes
        _, s, V = observable_modes(A.tobytes())
        # Singular response of the two successive analytical updates.
        denom = s*s + 2.e-6
        response = (s / denom) * (1 + 2.e-6 / denom)
        target = (V @ (span*u + low)) / response[:, None]
        B = s[:, None] * V
        prior = register(B, target, reference, points, s)
        prior += correct(B, target - B @ prior, points)
        prior -= prior.mean(axis=0)
        prior[:, :6] = prior[:, -6:] = 0.
        return (prior - low) / span


from functools import lru_cache


@lru_cache(maxsize=2)
def geometry(coords):
    from scipy.spatial.distance import cdist
    p = np.frombuffer(coords, dtype=np.float64).reshape(-1, 3)
    d = cdist(p, p)
    # Prefer broad regional changes. The square-root spectrum makes the
    # coefficient penalty an inverse-covariance penalty on the field.
    centered = p - p.mean(axis=0)
    xyz = centered / np.linalg.norm(centered, axis=1).max()
    K = 2 * xyz @ xyz.T + np.exp(-.5*(d/28)**2)
    K -= K.mean(axis=0)
    K -= K.mean(axis=1, keepdims=True)
    eig, vectors = np.linalg.eigh(K)
    basis = vectors[:, -32:] * np.sqrt(eig[-32:].clip(min=0))
    W = np.exp(-.5*(d/8)**2)
    L = np.diag(W.sum(axis=1)) - W
    return np.column_stack([np.ones(len(p)), basis]), L.T @ L


@lru_cache(maxsize=8)
def residual_map(matrix, coords):
    _, roughness = geometry(coords)
    B = np.frombuffer(matrix, dtype=np.float64).reshape(-1, len(roughness))
    system = B.T @ B + .002*np.eye(len(roughness)) + .0002*roughness
    return np.linalg.solve(system, B.T)


def correct(B, residual, points):
    from scipy.ndimage import gaussian_filter1d
    delta = residual_map(B.tobytes(), points.tobytes()) @ residual
    return gaussian_filter1d(delta, 1.3, axis=1)


def coarse(template, target, time):
    from scipy.interpolate import CubicSpline
    spline = CubicSpline(time, template, axis=1)
    best = np.inf
    for rate in np.linspace(.82, 1.21, 8):
        for offset in range(-14, 15, 2):
            loc = (time * rate + offset).clip(time[0], time[-1])
            x = spline(loc)
            gain = np.clip(np.sum(target*x) / (np.sum(x*x) + 1.e-16), .4, 1.7)
            loss = np.sum((target - gain*x)**2)
            if loss < best:
                best = loss
                result = rate, offset, gain
    return result


def register(B, target, ref, points, s):
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import minimize
    from scipy.interpolate import CubicSpline

    n, T = ref.shape
    mid = (T - 1) / 2
    time = np.arange(T) - mid
    # Limit domination by the largest singular modes under conductor error.
    weight = 1 / np.sqrt(1 + (s/.046)**2)
    # Register on the well-observed part of the torso spectrum.
    # Retain the remaining modes for the morphology update.
    B = (B * weight[:, None])[:15]
    target = (target * weight[:, None])[:15]
    rate, offset, gain = coarse(B @ ref, target, time)
    D, _ = geometry(points.tobytes())
    k = D.shape[1]
    width = max(10., T/6)
    clock = np.vstack([time/32, np.exp(-.5*(time/width)**2),
                       time/width * np.exp(-.5*(time/width)**2)])
    z = np.zeros(2*k + len(clock))
    z[0] = offset
    z[k] = (gain - 1)/.05
    z[2*k] = 32*(rate - 1)
    rows = np.arange(n, dtype=np.int32)[:, None] * T

    def transform(z, frames):
        delay = D @ z[:k]
        amp = 1 + .05 * (D @ z[k:2*k])
        loc = delay[:, None] + (time + mid + z[2*k:] @ clock)[frames]
        return amp[:, None], loc.clip(0, T-1.000001)

    def objective(z):
        amp, loc = transform(z, frames)
        i = loc.astype(np.int32)
        idx = i + rows
        f = table[idx]
        derivative = table[idx+1] - f
        f += (loc-i)*derivative
        e = B @ (amp*f) - tgt
        # Suppress slow morphology errors when fitting conduction.
        de = np.diff(e, axis=1)
        cost = np.sum(e*e) + hp*np.sum(de*de) + z @ (penalty*z)
        e[:, 1:] += hp*de
        e[:, :-1] -= hp*de
        back = B.T @ e
        grad_amp = np.einsum('ij,ij->i', back, f)
        back *= derivative * amp
        grad = np.concatenate([D.T @ back.sum(1), .05*D.T @ grad_amp,
                               clock[:, frames] @ back.sum(0)])
        return .5*cost, grad + penalty*z

    scale = np.sum(target**2) / 32
    reg = np.ones_like(z)
    reg[[0,k,2*k]] = .02
    for blur, hp, strength, steps, stride in [(2., 0., .003, 10, 3),
                                               (.62, 55., .0035, 27, 1)]:
        frames = slice(6, T-6, stride)
        table = gaussian_filter1d(ref, blur, axis=1).ravel()
        tgt = gaussian_filter1d(target, blur, axis=1)[:, frames]
        penalty = strength * scale * reg / stride
        z = minimize(objective, z, jac=True, method='L-BFGS-B',
                     options={'maxiter': steps, 'maxcor': 12}).x
    amp, loc = transform(z, slice(None))
    coeff = CubicSpline(np.arange(T), ref, axis=1).c
    i = loc.astype(int)
    dx = loc - i
    a, b, c, d = coeff[:, i, np.arange(n)[:, None]]
    return amp * (((a*dx+b)*dx+c)*dx+d)
