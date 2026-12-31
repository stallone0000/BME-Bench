"""Control 3: Decoupled / naive threshold + naive mean bone + 1D linear shift + simple smoothing."""
from scipy.ndimage import gaussian_filter as _gf_naive

def recover(case):
    plan = case["plan"]
    offset = case["offset"]
    hu = case["hu"]
    bone = case["bone"]
    T, Z, A, K = hu.shape
    theta = 2.0 * np.pi * np.arange(A) / A
    ct, st = np.cos(theta), np.sin(theta)
    out = np.empty((T, Z, A), dtype=np.float64)
    for t in range(T):
        # Naive mean of bone (vulnerable to correlated outliers)
        dx, dy = np.mean(bone[t], axis=0)
        hu_t = hu[t]
        obs = np.all(np.isfinite(hu_t), axis=-1)
        u = np.zeros((Z, A), dtype=np.float64)
        for z in range(Z):
            for a in range(A):
                if not obs[z, a]:
                    continue
                prof = hu_t[z, a]
                # Naive -500 HU crossing from tissue inward to air outward
                below = np.where(prof < -500.0)[0]
                if len(below) == 0:
                    u[z, a] = float(offset[-1])
                elif below[0] == 0:
                    u[z, a] = float(offset[0])
                else:
                    k = below[0]
                    v0, v1 = prof[k - 1], prof[k]
                    frac = (-500.0 - v0) / (v1 - v0) if abs(v1 - v0) > 1e-6 else 0.5
                    u[z, a] = float(offset[k - 1] + np.clip(frac, 0.0, 1.0))
        # Naive linear shift removal and inpaint
        r_est = plan + u - (dx * ct[None, :] + dy * st[None, :])
        delta = np.where(obs, r_est - plan, 0.0)
        w = obs.astype(np.float64)
        for _ in range(8):
            nm = _gf_naive(delta * w, sigma=(1.0, 1.5), mode=("nearest", "wrap"))
            dn = _gf_naive(w, sigma=(1.0, 1.5), mode=("nearest", "wrap"))
            delta = np.where(obs, r_est - plan, nm / np.maximum(dn, 1e-8))
            w = np.where(obs, 1.0, np.minimum(1.0, dn * 2.0))
        out[t] = np.clip(plan + _gf_naive(delta, sigma=(0.7, 1.0), mode=("nearest", "wrap")), 20.0, 120.0)
    return out
