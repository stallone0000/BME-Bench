#!/bin/bash
set -euo pipefail
cd /workspace
python3 - <<'PY'
from pathlib import Path
path = Path("decoder.py")
path.write_text(path.read_text().replace("return x_fused, out",
    "return x_temporal, attn_weights.squeeze(-1), out"))
path = Path("alignment.py")
base = path.read_text().split("def recover(")[0]
path.write_text(base + r'''def recover(y, valid, modes, pilot, aux, basis, sigma):
    # Each update estimates all three contact curves jointly with a new
    # source field. Eliminate the local coefficients before the global solve.
    k = len(basis)
    nominal = np.r_[np.ones(k), np.zeros(2*k)]
    # Shrink deviations about the (unknown) mean of each contact.
    penalty = np.kron(np.diag([29., 72., 43.]), np.eye(k)-.96/k)
    penalty += np.diag(np.repeat([1.7, .48, .8], k))
    refs = (aux[:,None,:]*basis).reshape(2*k,-1)
    refs = np.broadcast_to(refs,(len(y),*refs.shape))
    f = np.fft.rfftfreq(y.shape[1],1/256)
    # Soft prior on the spectral tails, retaining the whole pass band.
    power = (2200/(1+f)**1.75 + 2000*np.exp(-.5*((f-10.7)/2.)**2)
             + 490*np.exp(-.5*((f-21.5)/4.3)**2))
    ridge = 1/power
    band = (f>=4)&(f<=40)

    def project(a, filt=band):
        return np.fft.irfft(np.fft.rfft(a)*filt)

    from scipy.ndimage import uniform_filter1d
    def energy(q):
        return uniform_filter1d(q, 11, axis=1, mode="nearest")

    x = np.zeros_like(y)
    gain = np.ones_like(y)
    source = np.zeros((modes.shape[1], y.shape[1]))
    residual = y - pilot
    for j, scale in enumerate([15., 7., 3., 1.8, 1., .6, .35, .2, 0., 0., 0.]):
        # Anneal the influence cutoff as the sensor and neural estimates settle.
        variance = sigma**2 + scale**2
        r2 = residual**2/variance
        if j < 4:
            w = valid/variance / (1+r2/6)
        else:
            # Reduce influence of entire pop trains, including samples
            # at zero crossings that individually look valid.
            grouped = energy(np.minimum(r2,64)*valid)/np.maximum(energy(valid*1.), .25)
            w = valid/variance / (1+(r2/13)**2) / (1+(grouped/6)**3)


        D = np.concatenate([(x+pilot)[:,None,:]*basis, refs], axis=1)
        dw = D*w[:,None,:]
        normal = dw@D.transpose(0,2,1) + penalty
        inv = np.linalg.inv(normal)
        influence = inv@dw
        def local(a):
            return (influence@a[...,None]).squeeze(-1)
        def render(c):
            return (c[:,None,:]@D).squeeze(1)
        def eliminate(a):
            return a - render(local(a))
        def adjoint(a):
            return modes.T@(gain*w*a)
        # Linearization around x: D c + gain * (new_x - x).
        target = y + gain*x
        prior = (inv@(penalty@nominal))
        rhs = project(adjoint(eliminate(target)-render(prior)))
        def apply(s):
            return project(adjoint(eliminate(gain*(modes@s)))) + project(s, ridge*band)
        gram = (modes.T*(gain**2*w).mean(axis=1))@modes
        val, vec = np.linalg.eigh(gram)
        filt = band/(val[:,None]+ridge)
        def condition(e):
            return vec@project(vec.T@e, filt)

        r = rhs-apply(source)
        z = condition(r)
        d = z.copy()
        dot = np.sum(r*z)
        # Warm start between robust reweightings.
        tol = max(1e-18, 1e-9*dot)
        for it in range(12 if j<5 else 24):
            if dot <= tol:
                break
            a = apply(d)
            step = dot/np.sum(a*d)
            source += step*d
            r -= step*a
            z = condition(r)
            nxt = np.sum(r*z)
            d = z+(nxt/dot)*d
            dot = nxt
        x = modes@project(source)
        c = local(target-gain*x)+prior
        c[:,:k] = c[:,:k].clip(.50,1.55)
        gain = c[:,:k]@basis
        residual = y - gain*(x+pilot) - c[:,k:]@refs[0]
    return x, gain


class Stream:
    def __init__(self):
        self.R = np.zeros((20, 20))
        self.n = 0

    def step(self, packet):
        x, gain = recover(**packet)
        self.R = EA_online(x, self.R, self.n)
        self.n += 1
        values, vectors = np.linalg.eigh(self.R + np.eye(len(x)))
        z = (vectors * (1/np.sqrt(values))) @ (vectors.T @ x)
        return x, gain, z
''')
PY
