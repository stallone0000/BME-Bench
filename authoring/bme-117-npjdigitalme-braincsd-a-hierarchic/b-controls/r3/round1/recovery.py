"""Inference for the multi-echo phantom's calibrated readout."""

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, softmax
from threadpoolctl import threadpool_limits


def pearson_gram(gram):
    scale = np.sqrt(np.diagonal(gram, axis1=-2, axis2=-1))
    return gram / scale[..., :, None] / scale[..., None, :]


class Readout:
    def __init__(self, signal, scan):
        self.scan = scan
        self.y = np.asarray(signal, dtype=np.float64)
        self.t, self.v = self.y.shape
        self.basis = scan["basis"]
        self.l = self.basis.shape[1]
        self.n = scan["nuisance"]
        self.q = self.n.shape[1]
        self.network = scan["network"]
        self.packet = scan["packet"]
        self.g = len(scan["decay"])
        self.packet_mask = np.eye(self.g)[self.packet]
        self.sens = scan["sensitivity"]
        self.h = scan["memory"][:, self.network]
        self.a = 1.0 / np.sqrt(1.0 - self.h**2)
        self.z = np.zeros((self.l, self.v))
        self.beta = np.zeros((self.q, self.v))
        self.d = np.zeros((self.t, self.g))
        self.delay = np.full(self.v, float(scan["span"]) / 2)
        self.valid = scan["valid"]
        self.sigma = scan["sigma"]
        self.rate = 0.02
        self.var_extra = 0.0
        self.set_prior(np.tile(np.eye(self.v), (self.l, 1, 1)))
        self.row = np.arange(self.t * self.v)
        self.source = (scan["index"] + np.arange(self.t)[:, None, None] * self.v).ravel()
        lag = np.arange(self.t)[:, None] - np.arange(self.t)[None, :]
        self.history = np.eye(self.t) + np.where(
            lag > 0, (scan["decay"][:, None, None] - 1)
            * scan["decay"][:, None, None] ** np.maximum(lag - 1, 0), 0
        )
        ar = np.eye(self.t) - float(scan["ar"]) * np.eye(self.t, k=-1)
        self.motion_factor = ar / max(float(scan["sd"]), 1e-6)
        self.motion_precision = self.motion_factor.T @ self.motion_factor
        self.span = float(scan["span"])
        max_delay = int(np.ceil(self.span))
        frame = np.arange(self.t)
        integers = self.basis[np.maximum(frame[None, :] - np.arange(max_delay + 1)[:, None], 0)]
        shifts = scan["shift"][None, :, None, None]
        self.integer_basis = (1 - shifts) * integers[:, None] + shifts * integers[
            :, None, np.minimum(frame + 1, self.t - 1)
        ]
        self.design = self.delayed_basis(self.delay)
        self.refresh()

    def innovations(self, z):
        e = z.copy()
        e[1:] -= self.h[1:] * z[:-1]
        return e * self.a

    def carry_adjoint(self, e):
        z = e * self.a
        z[:-1] -= self.h[1:] * z[1:]
        return z

    def set_prior(self, cov):
        self.cov = cov
        ident = np.eye(self.v)
        self.prior = np.array([cho_solve((cholesky(c, lower=True), True), ident) for c in cov])
        parcel = np.arange(self.v)
        event = np.arange(self.l)
        precision = self.prior[:, parcel, parcel].T * self.a.T**2
        self.local_prior = np.zeros((self.v, self.l, self.l))
        self.local_prior[:, event, event] = precision
        self.local_prior[:, event[:-1], event[:-1]] += self.h[1:].T**2 * precision[:, 1:]
        off = -self.h[1:].T * precision[:, 1:]
        self.local_prior[:, event[1:], event[:-1]] = off
        self.local_prior[:, event[:-1], event[1:]] = off

    def prior_apply(self, z):
        e = (self.prior @ self.innovations(z)[..., None])[..., 0]
        return self.carry_adjoint(e)

    def delayed_basis(self, delay):
        k = delay.astype(int)
        f = (delay - k)[:, None, None]
        p = np.arange(len(delay))
        return (1-f) * self.integer_basis[k, p] + f * self.integer_basis[
            np.minimum(k+1, len(self.integer_basis)-1), p
        ]

    def mix_operator(self, d):
        w = self.scan["mix"].copy()
        transfer = self.scan["slope"] * d[:, self.packet]
        w[:, :, 0] -= transfer
        w[:, :, 1] += transfer
        operator = sparse.csr_matrix(
            (w.ravel(), (np.repeat(self.row, 3), self.source)),
            shape=(self.row.size, self.row.size),
        )
        squared = operator.copy()
        squared.data **= 2
        return operator, squared, operator.diagonal().reshape(self.t, self.v)

    def field(self, z):
        return (self.design @ z.T[..., None])[..., 0].T

    def history_field(self, d):
        return (self.history @ d.T[..., None])[..., 0].T

    def refresh(self):
        self.mix, self.mix2, self.own_mix = self.mix_operator(self.d)
        self.f = self.field(self.z)
        motion = self.history_field(self.d)[:, self.packet] * self.sens
        self.resid = self.y - (self.mix @ self.f.ravel()).reshape(self.t, self.v)
        self.resid -= self.n @ self.beta + motion

    def weights(self, robust):
        sigma = np.sqrt(self.sigma**2 + self.var_extra**2)
        if not robust:
            return self.valid / (sigma * np.maximum(sigma, np.abs(self.resid) / 2.6))
        return self.valid * self.clean_probability(self.resid, sigma) / sigma**2

    def clean_probability(self, residual, sigma):
        mag = np.abs(residual)
        clean = np.exp(-0.5 * (mag / sigma)**2) / (np.sqrt(2*np.pi) * sigma)
        impulse = (ndtr((mag-.9)/sigma) - ndtr((mag-4.)/sigma)
                   + ndtr((-mag-.9)/sigma) - ndtr((-mag-4.)/sigma)) / 6.2
        p = (1-self.rate) * clean / np.maximum((1-self.rate)*clean + self.rate*impulse, 1e-300)
        # Both likelihood components are small for residuals outside the impulse range.
        p = np.where(mag > 4, 0, p)
        return np.maximum(p, 0.00015)

    def motion_design(self):
        ix = self.scan["index"]
        return self.scan["slope"] * (
            np.take_along_axis(self.f, ix[:, :, 1], axis=1)
            - np.take_along_axis(self.f, ix[:, :, 0], axis=1)
        )

    def measurement_diagonal(self, weight):
        return (self.mix2.T @ weight.ravel()).reshape(self.t, self.v)

    def fit_motion(self, weight):
        a = self.motion_design()
        chol = self.motion_cholesky(weight, a)
        grad = self.motion_adjoint(weight * self.resid, a) - self.motion_precision @ self.d
        step = np.stack([cho_solve((c, True), b) for c, b in zip(chol, grad.T)], axis=1)
        self.d = np.clip(self.d + step, -1, 1)
        self.refresh()

    def motion_cholesky(self, w, a):
        diag = ((w * a**2) @ self.packet_mask).T
        cross = ((w * a * self.sens) @ self.packet_mask).T
        spin = ((w * self.sens**2) @ self.packet_mask).T
        ab = cross[:, :, None] * self.history
        mat = self.motion_precision + ab + ab.swapaxes(1, 2)
        mat += self.history.swapaxes(1, 2) @ (spin[:, :, None] * self.history)
        frame = np.arange(self.t)
        mat[:, frame, frame] += diag
        return [cholesky(m, lower=True, check_finite=False) for m in mat]

    def motion_adjoint(self, u, a):
        spin = ((u * self.sens) @ self.packet_mask).T
        hist = (self.history.swapaxes(1, 2) @ spin[..., None])[..., 0].T
        return (u * a) @ self.packet_mask + hist

    def linear_system(self, w, move):
        """Linearized measurement and prior, preconditioned by parcels and packets."""
        diag = self.measurement_diagonal(w)
        design_t = self.design.swapaxes(1, 2)
        cross = design_t @ ((self.own_mix * w).T[:, :, None] * self.n)
        zz = design_t @ (diag.T[:, :, None] * self.design) + self.local_prior
        bb = self.n.T @ (w.T[:, :, None] * self.n) + np.eye(self.q)
        local = np.concatenate((
            np.concatenate((zz, cross), axis=2),
            np.concatenate((cross.swapaxes(1, 2), bb), axis=2),
        ), axis=1)
        size = self.l + self.q
        parcel_inverse = np.array([
            cho_solve((cholesky(m, lower=True, check_finite=False), True), np.eye(size),
                      check_finite=False)
            for m in local
        ])
        a = self.motion_design() if move else np.zeros_like(self.y)
        motion_inverse = np.array([
            cho_solve((chol, True), np.eye(self.t), check_finite=False)
            for chol in self.motion_cholesky(w, a)
        ]) if move else None
        n_parcel = self.v * size

        def split(vector):
            p = vector[:n_parcel].reshape(size, self.v)
            return p[:self.l], p[self.l:], vector[n_parcel:].reshape(-1, self.g)

        def adjoint(u):
            field = (self.mix.T @ u.ravel()).reshape(self.t, self.v)
            z = (design_t @ field.T[..., None])[..., 0].T
            beta = self.n.T @ u
            if move:
                return np.concatenate((z.ravel(), beta.ravel(), self.motion_adjoint(u, a).ravel()))
            return np.concatenate((z.ravel(), beta.ravel()))

        def apply(vector):
            z, beta, d = split(vector)
            pred = (self.mix @ self.field(z).ravel()).reshape(self.t, self.v) + self.n @ beta
            if move:
                pred += a * d[:, self.packet] + self.history_field(d)[:, self.packet] * self.sens
            out = adjoint(w * pred)
            p, b, m = split(out)
            p += self.prior_apply(z)
            b += beta
            if move:
                m += self.motion_precision @ d
            return out

        def precondition(vector):
            parcels = vector[:n_parcel].reshape(size, self.v).T
            p = (parcel_inverse @ parcels[..., None])[..., 0].T.ravel()
            if move:
                d = vector[n_parcel:].reshape(self.t, self.g).T
                m = (motion_inverse @ d[..., None])[..., 0].T.ravel()
                return np.concatenate((p, m))
            return p

        return apply, precondition, adjoint, split, parcel_inverse, motion_inverse

    def fit(self, w, steps=32, move=True, cavity=False, moments=False):
        system = self.linear_system(w, move)
        apply, precondition, adjoint, split, parcel_inverse, motion_inverse = system
        residual = self.resid
        if cavity:
            var = self.readout_variance(parcel_inverse, motion_inverse)
            shrinkage = 1 - np.clip(w*var, 0, .82)
            if moments:
                w, residual = self.robust_site(w, var, shrinkage)
            else:
                p = self.clean_probability(self.resid / shrinkage, self.sigma / np.sqrt(shrinkage))
                w = self.valid * p / self.sigma**2
            apply, precondition, adjoint, split, _, _ = self.linear_system(w, move)
        rhs = adjoint(w * residual)
        p, b, m = split(rhs)
        p -= self.prior_apply(self.z)
        b -= self.beta
        if move:
            m -= self.motion_precision @ self.d
        delta = pcg(apply, precondition, rhs, steps)
        if move:
            _, _, dd = split(delta)
            saturated = np.abs(self.d + dd) > 1
            if saturated.any():
                fixed = np.zeros_like(delta)
                _, _, fixed_motion = split(fixed)
                fixed_motion[saturated] = np.sign((self.d + dd)[saturated]) - self.d[saturated]
                free = np.ones_like(delta)
                _, _, free_motion = split(free)
                free_motion[saturated] = 0
                reduced_rhs = (rhs - apply(fixed)) * free
                delta = fixed + pcg(
                    lambda x: free * apply(x * free),
                    lambda x: free * precondition(x * free),
                    reduced_rhs, steps, initial=(delta - fixed)*free,
                )
        dz, db, dd = split(delta)
        self.z += dz
        self.beta += db
        if move:
            self.d = np.clip(self.d + dd, -1, 1)
        self.refresh()
        return w

    def readout_variance(self, parcel_inverse, motion_inverse):
        zz = parcel_inverse[:, :self.l, :self.l]
        bb = parcel_inverse[:, self.l:, self.l:]
        zb = parcel_inverse[:, :self.l, self.l:]
        field_var = np.sum((self.design @ zz)*self.design, axis=2).T
        nuisance_var = np.sum((self.n @ bb)*self.n, axis=2).T
        field_nuisance = np.sum((self.design @ zb)*self.n, axis=2).T
        var = (self.mix2 @ field_var.ravel()).reshape(self.t, self.v)
        var += nuisance_var + 2*self.own_mix*field_nuisance
        a = self.motion_design()
        d_var = np.diagonal(motion_inverse, axis1=1, axis2=2).T[:, self.packet]
        r_cov = self.history @ motion_inverse
        r_var = np.sum(r_cov*self.history, axis=2).T[:, self.packet]
        dr = np.diagonal(r_cov, axis1=1, axis2=2).T[:, self.packet]
        var += .8*(a**2*d_var + self.sens**2*r_var + 2*a*self.sens*dr)
        return var

    def robust_site(self, w, var, shrinkage):
        """Moment match the clean Gaussian and the two allowed spike intervals."""
        cavity_var = np.maximum(np.minimum(var, .82 / np.maximum(w, 1e-10)) / shrinkage, 1e-10)
        total_var = self.sigma**2 + cavity_var
        total_sd = np.sqrt(total_var)
        residual = self.resid / shrinkage
        magnitude = np.abs(residual)
        mass = np.zeros_like(magnitude)
        first = np.zeros_like(magnitude)
        second = np.zeros_like(magnitude)
        for lo, hi in ((-4, -.9), (.9, 4)):
            a, b = (lo-magnitude)/total_sd, (hi-magnitude)/total_sd
            # Using the nearer tail in the CDF difference avoids cancellation.
            interval = np.where(a > 0, ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))
            phi_a = np.exp(-.5*a*a) / np.sqrt(2*np.pi)
            phi_b = np.exp(-.5*b*b) / np.sqrt(2*np.pi)
            mass += interval
            first += phi_a-phi_b
            second += interval + a*phi_a-b*phi_b
        clean = (1-self.rate)*np.exp(-.5*magnitude**2/total_var)/(np.sqrt(2*np.pi)*total_sd)
        impulse_density = self.rate / 6.2
        normalizer = np.maximum(clean + impulse_density*mass, 1e-300)
        spike_mean = impulse_density * (magnitude*mass + total_sd*first) / normalizer
        spike_var = impulse_density * (
            magnitude**2*mass + 2*magnitude*total_sd*first + total_var*second
        ) / normalizer - spike_mean**2
        gain = cavity_var / total_var
        posterior_var = gain*self.sigma**2 + gain**2*np.maximum(spike_var, 0)
        posterior_step = gain*(residual - np.sign(residual)*spike_mean) - (residual-self.resid)
        precision = np.clip(1/posterior_var-1/cavity_var, .00015/self.sigma**2, 1/self.sigma**2)
        score = posterior_step*(precision+1/cavity_var) + (residual-self.resid)/cavity_var
        # The large-residual tail can have negligible probability under either component.
        excessive = np.abs(residual) > 4.5 + 4*total_sd
        precision = np.where(excessive, .00015/self.sigma**2, precision)
        score = np.where(excessive, precision*self.resid, score)
        return self.valid*precision, score/precision

    def posterior_draws(self, w, count=20):
        """Draw conditional common-grid errors by perturbing the Gaussian normal equations."""
        apply, precondition, adjoint, split, _, _ = self.linear_system(w, move=True)
        factor = np.array([cholesky(p, lower=True, check_finite=False) for p in self.prior])
        random = np.random.default_rng(5831)
        sqrt_w = np.sqrt(w)
        draws = []
        for _ in range(count):
            rhs = adjoint(sqrt_w * random.standard_normal(self.y.shape))
            z, beta, d = split(rhs)
            z += self.carry_adjoint((factor @ random.standard_normal((*self.z.shape, 1)))[..., 0])
            beta += random.standard_normal(self.beta.shape)
            d += self.motion_factor.T @ random.standard_normal(self.d.shape)
            sample, _, _ = split(pcg(apply, precondition, rhs, steps=27, relative=2e-7))
            draws.append(self.basis @ sample)
        return np.array(draws)

    def profile(self, w, search=False, evidence=False, independent=False, average_delay=False):
        """Profile each source delay with its atlas and nuisance coefficients integrated out."""
        diag = self.measurement_diagonal(w)
        back = (self.mix.T @ (w*self.resid).ravel()).reshape(self.t, self.v)
        own_n = self.n @ self.beta
        rhs = back + diag*self.f + w*self.own_mix*own_n
        beta_rhs = self.n.T @ (w * (self.resid + own_n + self.own_mix*self.f))
        local_rhs = (self.local_prior @ self.z.T[..., None])[..., 0].T - self.prior_apply(self.z)
        if independent:
            prior = np.zeros_like(self.local_prior)
            ix = np.arange(self.l)
            p = self.a.T**2
            prior[:, ix, ix] = p
            prior[:, ix[:-1], ix[:-1]] += self.h[1:].T**2 * p[:, 1:]
            prior[:, ix[1:], ix[:-1]] = prior[:, ix[:-1], ix[1:]] = -self.h[1:].T*p[:, 1:]
            local_rhs.fill(0)
        else:
            prior = self.local_prior
        grid = np.unique(np.r_[np.linspace(0, self.span, int(np.ceil(self.span/.28)) + 1),
                               np.arange(1, self.span, 1.)])
        post_e, post_var = (np.empty_like(self.z), np.empty_like(self.z)) if evidence else (None, None)
        for v in range(self.v):
            n_chol = cholesky(self.n.T @ (w[:, v, None]*self.n) + np.eye(self.q),
                              lower=True, check_finite=False)
            n_whiten = solve_triangular(n_chol, (w[:, v] * self.own_mix[:, v])*self.n.T,
                                        lower=True, check_finite=False)
            beta_whiten = solve_triangular(n_chol, beta_rhs[:, v], lower=True, check_finite=False)
            y = rhs[:, v] - n_whiten.T @ beta_whiten
            sqrt_w = np.sqrt(diag[:, v])

            def evaluate(delay):
                k = int(delay)
                f = delay - k
                d = (1-f)*self.integer_basis[k, v] + f*self.integer_basis[
                    min(k+1, len(self.integer_basis)-1), v
                ]
                r = sqrt_w[:, None]*d
                nuisance_cross = n_whiten @ d
                info = r.T @ r - nuisance_cross.T @ nuisance_cross + prior[v]
                target = d.T @ y + local_rhs[:, v]
                chol = cholesky(info, lower=True, check_finite=False)
                whitened = solve_triangular(chol, target, lower=True, check_finite=False)
                score = 2*np.log(chol.diagonal()).sum() - whitened @ whitened
                return score, chol, whitened

            chosen = self.delay[v]
            if search and self.span > 0:
                costs = np.array([evaluate(t)[0] for t in grid])
                best = int(costs.argmin())
                lo, hi = grid[max(0, best-1)], grid[min(len(grid)-1, best+1)]
                result = minimize_scalar(lambda t: evaluate(t)[0], bounds=(lo, hi),
                                         method="bounded", options={"xatol": .008})
                candidate = result.x if result.fun < costs[best] else grid[best]
                chosen = candidate
                if average_delay:
                    offsets = np.array([-.32, -.18, -.10, -.05, -.025, 0, .025, .05, .10, .18, .32])
                    points = np.unique(np.r_[grid, np.clip(candidate+offsets, 0, self.span)])
                    log_density = -.5 * np.array([evaluate(t)[0] for t in points])
                    density = np.exp(log_density - log_density.max())
                    widths = np.diff(points)
                    areas = .5 * widths * (density[:-1] + density[1:])
                    first_moment = np.sum(
                        points[:-1]*areas + widths**2*(density[:-1] + 2*density[1:])/6
                    )
                    chosen = first_moment / areas.sum()
                self.delay[v] = chosen
            if evidence:
                _, chol, whitened = evaluate(chosen)
                z = solve_triangular(chol.T, whitened, lower=False, check_finite=False)
                inv = solve_triangular(chol, np.eye(self.l), lower=True, check_finite=False)
                transform = inv.copy()
                transform[:, 1:] -= inv[:, :-1] * self.h[1:, v]
                post_var[:, v] = self.a[:, v]**2 * np.sum(transform**2, axis=0)
                post_e[:, v] = self.a[:, v] * np.r_[z[0], z[1:] - self.h[1:, v]*z[:-1]]
        self.design = self.delayed_basis(self.delay)
        self.refresh()
        return post_e, post_var


def pcg(apply, precondition, rhs, steps, relative=1e-10, initial=None):
    x = np.zeros_like(rhs) if initial is None else initial.copy()
    r = rhs.copy() if initial is None else rhs - apply(x)
    u = precondition(r)
    direction = u.copy()
    energy = r @ u
    tolerance = max(energy * relative, 1e-16)
    for _ in range(steps):
        if energy <= tolerance:
            break
        image = apply(direction)
        scale = energy / (direction @ image)
        x += scale * direction
        r -= scale * image
        u = precondition(r)
        new_energy = r @ u
        direction *= new_energy / energy
        direction += u
        energy = new_energy
    return x


def infer_schedule(scan, e, var):
    """Compare the ordered recruitment pairs using the marginal event likelihoods."""
    library = scan["library"]
    gates = scan["gate"][:, scan["network"]]
    blocks = scan["block"]
    v = e.shape[1]
    diag = np.arange(v)
    info = np.maximum(1 - var, 0.0001)
    measurements = e / info
    # The initial likelihood is conditioned on estimated mixing and transit.
    # Retain some uncertainty for those estimates in well-measured parcels.
    noise = np.clip(var / info, .001, 1e4) + .008
    pairs = [(i, j) for i in range(len(library)) for j in range(len(library)) if i != j]
    if not pairs:
        pairs = [(0, 0)]
    prior = np.empty((len(gates), v, v))
    for block, gate in enumerate(gates):
        a, b = np.sqrt(gate), np.sqrt(1-gate)
        first = library * (a[:, None]*a)
        second = library * (b[:, None]*b)
        selected = np.flatnonzero(blocks == block)
        scores = np.zeros(len(pairs))
        for p, (i, j) in enumerate(pairs):
            cov = first[i] + second[j]
            for event in selected:
                cov[diag, diag] = 1 + noise[event]
                chol = cholesky(cov, lower=True, check_finite=False)
                u = solve_triangular(chol, measurements[event], lower=True, check_finite=False)
                scores[p] -= np.log(chol.diagonal()).sum() + .5*(u @ u)
        weights = softmax(scores / 1.20)
        i, j = np.array(pairs).T
        prior[block] = (np.bincount(i, weights, minlength=len(library)) @ first.reshape(len(library), -1)
                        + np.bincount(j, weights, minlength=len(library)) @ second.reshape(len(library), -1)
                        ).reshape(v, v)
    return prior[blocks]


def recover(signal, scan):
    with threadpool_limits(limits=1, user_api="blas"):
        model = Readout(signal, scan)
        model.var_extra = .24
        model.fit_motion(model.weights(False))
        model.profile(model.weights(False), search=True)
        model.fit(model.weights(False))
        model.var_extra = .10
        model.fit(model.weights(False))
        model.profile(model.weights(False), search=True)
        model.fit(model.weights(False))
        model.var_extra = .03
        model.fit(model.weights(True))
        model.profile(model.weights(True), search=True)
        model.fit(model.weights(True))
        model.var_extra = 0
        model.rate = float(np.clip(np.mean(np.abs(model.resid[model.valid]) > .78), .002, .047))
        weight = model.fit(model.weights(True), cavity=True)
        e, var = model.profile(weight, evidence=True, independent=True)
        model.set_prior(infer_schedule(scan, e, var))
        for _ in range(3):
            model.fit(model.weights(True))
            model.profile(model.weights(True), search=True)
        weight = model.fit(model.weights(True), steps=44, cavity=True)
        model.profile(weight, search=True, average_delay=True)
        weight = model.fit(weight, steps=44, cavity=True, moments=True)
        _, uncertainty = model.profile(weight, evidence=True, independent=True)
        draws = model.posterior_draws(weight)
        series = model.basis @ model.z
        peak = np.max(np.abs(series), axis=0)
        series *= np.minimum(1., np.nextafter(10., 0.) / np.maximum(peak, 1.))
        return series, (model.cov, model.prior, uncertainty, draws)


def carried_basis(scan):
    """Map unit event innovations to common-grid time points by network."""
    memory = scan["memory"]
    profiles = scan["basis"]
    carried = np.repeat(profiles[None], memory.shape[1], axis=0)
    for event in range(len(memory)-2, -1, -1):
        carried[:, :, event] += memory[event+1, :, None] * carried[:, :, event+1]
    return carried * np.sqrt(1-memory.T[:, None, :]**2)


def connectivity(individual, scan, series, context):
    with threadpool_limits(limits=1, user_api="blas"):
        covariance, precision, uncertainty, draws = context
        n = scan["network"]
        v = len(n)
        event_uncertainty = precision.copy()
        diag = np.arange(v)
        event_uncertainty[:, diag, diag] += np.maximum(1/np.maximum(uncertainty, 1e-6) - 1, 0)
        event_uncertainty = np.array([
            cho_solve((cholesky(p, lower=True, check_finite=False), True), np.eye(v),
                      check_finite=False)
            for p in event_uncertainty
        ])
        carried = carried_basis(scan)
        bounds = [slice(None)] + [
            slice(i*len(series)//5, (i+1)*len(series)//5) for i in range(5)
        ]
        subject, cohort = [], []
        for idx, window in enumerate(bounds):
            profiles = carried[:, window]
            profiles = profiles - profiles.mean(axis=1, keepdims=True)
            weight = np.einsum("itl,jtl->lij", profiles, profiles)[:, n[:, None], n]
            x = series[window] - series[window].mean(axis=0)
            norms = np.linalg.norm(x, axis=0)
            measured_gram = individual[idx] * (norms[:, None] * norms)
            approximate = pearson_gram(measured_gram + np.sum(weight * event_uncertainty, axis=0))
            errors = draws[:, window] - draws[:, window].mean(axis=1, keepdims=True)
            plus, minus = x + errors, x - errors
            posterior = .5 * (
                pearson_gram(plus.swapaxes(1, 2) @ plus).mean(axis=0)
                + pearson_gram(minus.swapaxes(1, 2) @ minus).mean(axis=0)
            )
            subject.append(.25 * approximate + .75 * posterior)

            population = pearson_gram(np.sum(weight * covariance, axis=0))
            temporal = profiles @ profiles.swapaxes(1, 2)
            effective_rows = np.trace(temporal, axis1=1, axis2=2)**2 / np.sum(temporal**2, axis=(1, 2))
            bias = 1 / (48 * effective_rows.mean())
            cohort.append((1-bias)*population + bias*population**3)
        return np.array(subject), np.array(cohort)
