python3 - <<'PY'
from pathlib import Path
p=Path('unet.py')
p.write_bytes(p.read_bytes().split(b'    # EDIT BELOW\n')[0] + b'    # EDIT BELOW\n')
PY
cat >> unet.py <<'PY'
    def forward(self, model, features):
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=2):
            currents = _Reconstruction(model, features).run()
        return model.vector_to_volume(th.from_numpy(currents))


import numpy as np
from scipy.optimize import linear_sum_assignment


def _solve_three(g, r):
    """Solve a symmetric three-variable normal equation for each candidate."""
    a, b, c, d, e, f = g
    j = d*f - e*e
    k = c*e - b*f
    l = b*e - c*d
    m = a*f - c*c
    n = b*c - a*e
    o = a*d - b*b
    determinant = np.maximum(a*j + b*k + c*l, 1e-25)
    x, y, z = r
    return ((j*x + k*y + l*z) / determinant,
            (k*x + m*y + n*z) / determinant,
            (l*x + n*y + o*z) / determinant)


def _responsibility(residual, cutoff):
    # A narrow measurement component and a broad transient component.
    log_odds = np.clip(.5 * (residual**2 - cutoff**2), -60, 60)
    return .0015 + .9985 / (1 + np.exp(log_odds))


class _Reconstruction:
    def __init__(self, model, features):
        self.y, self.scale, self.profile, self.segments, pickups, self.weight = features
        self.events, self.channels = self.y.shape
        self.sites = len(model.xyz)
        self.distance = np.sum((model.xyz[:, None] - model.xyz[None, :])**2, axis=-1)
        self.fields = np.ascontiguousarray(model.fields.transpose(0, 2, 1, 3))
        self.flat = self.fields.reshape(2, self.sites, -1)
        self.widths = np.linspace(10., 30., 11)
        kernels = np.exp(-self.distance[:, None, :] / (2*self.widths[None, :, None]**2))
        kernels /= np.linalg.norm(kernels, axis=-1, keepdims=True)
        self.bank = np.stack([(kernels @ field).reshape(-1, self.channels, 3) for field in self.flat])
        self.gain = [np.ones(self.channels) for _ in pickups]
        self.pickup = pickups
        self.blend = .5
        self.fractions = None

    def nuisance(self, segment):
        return np.stack((self.gain[segment], self.pickup[segment]), axis=-1) / self.profile[:, None]

    def search(self, physical, assignment=False):
        """Profile out signed moment and the two nuisance amplitudes on the grid."""
        costs = np.empty((self.events, self.sites))
        widths = np.empty((self.events, self.sites), dtype=np.int8)
        nw = len(self.widths)
        for index, rows in enumerate(self.segments):
            data = self.y[rows]
            weight = self.weight[rows].astype(np.float32)
            basis = self.nuisance(index).astype(np.float32)
            wb = weight[:, :, None] * basis
            gram = basis.T @ wb
            chol = np.linalg.cholesky(gram + 1e-5*np.eye(2, dtype=np.float32))
            proj = np.linalg.solve(chol, wb.transpose(0, 2, 1))
            wy = (weight * data).astype(np.float32)
            wy -= np.sum(proj * (proj @ data.astype(np.float32)[..., None]), axis=1)
            response = (physical * (self.gain[index] / self.profile)[None, :, None]).astype(np.float32)
            channels = np.ascontiguousarray(response.transpose(2, 1, 0))
            rhs = [wy @ col for col in channels]
            p = [proj.reshape(-1, self.channels) @ col for col in channels]
            p = [part.reshape(len(data), 2, -1) for part in p]
            terms = []
            for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
                term = weight @ (channels[i] * channels[j])
                term -= p[i][:, 0] * p[j][:, 0] + p[i][:, 1] * p[j][:, 1]
                if i == j:
                    term += 2e-6 * np.mean(channels[i]**2, axis=0) * self.channels + 1e-9
                terms.append(term)
            moment = _solve_three(terms, rhs)
            power = sum(moment[i]*rhs[i] for i in range(3))
            loss = -power
            if self.fractions is not None:
                scale = self.scale[rows, None]
                norm = np.sqrt(sum(component**2 for component in moment)) * scale
                norm_ratio = np.maximum(.59/np.maximum(norm, 1e-8), norm/1.63)
                cov = _signal_covariance(physical).astype(np.float32)
                variance = sum(cov[:, i, j] * moment[i] * moment[j] * (1 if i == j else 2)
                               for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))
                frac = 1 / np.sqrt(np.maximum(variance, 1e-8))
                lo, hi = self.fractions
                ratio = np.maximum(lo/frac, frac/hi)
                loss += np.maximum(power, 1) * (
                    .65*np.maximum(np.log(norm_ratio), 0)**2 + .8*np.maximum(np.log(ratio), 0)**2)
            loss = loss.reshape(len(data), self.sites, nw)
            best_width = loss.argmin(axis=-1)
            costs[rows] = np.take_along_axis(loss, best_width[..., None], axis=-1)[..., 0]
            widths[rows] = best_width
        centre = costs.argmin(axis=1)
        if assignment and self.sites <= self.events <= 2*self.sites:
            costs -= costs.min(axis=1, keepdims=True)
            required = (self.events + 1) * (costs.max() + 1)
            if self.events == self.sites:
                row, col = linear_sum_assignment(costs)
            else:
                row, col = linear_sum_assignment(np.concatenate((costs-required, costs), axis=1))
            centre[row] = col % self.sites
        return centre, self.widths[widths[np.arange(self.events), centre]], costs

    def local_field(self, centres, widths):
        distance = self.distance[centres]
        kernel = np.exp(-distance / (2*widths[:, None]**2))
        kernel /= np.linalg.norm(kernel, axis=1, keepdims=True)
        rate = distance / widths[:, None]**3
        derivative = kernel * (rate - np.sum(kernel**2 * rate, axis=1, keepdims=True))
        base = self.flat[0] + self.blend*(self.flat[1] - self.flat[0])
        joined = np.concatenate((base, self.flat[1]-self.flat[0]), axis=1)
        signal, interpolation = np.split(kernel @ joined, 2, axis=1)
        shape = (self.events, self.channels, 3)
        return (kernel, signal.reshape(shape), (derivative @ base).reshape(shape), interpolation.reshape(shape))

    def fit(self, centres, widths, steps, cutoff, update_weights=True):
        for iteration in range(steps + 1):
            kernel, signal, derivative, interpolation = self.local_field(centres, widths)
            design = np.empty((self.events, self.channels, 5))
            for index, rows in enumerate(self.segments):
                design[rows, :, :3] = signal[rows] * (self.gain[index]/self.profile)[None, :, None]
                design[rows, :, 3:] = self.nuisance(index)
            factor, coeff, residual = _linear_fit(design, self.weight, self.y)
            if iteration == steps:
                break
            tangent = np.einsum('bmc,bc->bm', derivative, coeff[:, :3])
            for index, rows in enumerate(self.segments):
                tangent[rows] *= self.gain[index] / self.profile
            tangent = _project(design, self.weight, factor, tangent[..., None])[..., 0]
            denom = np.sum(self.weight*tangent**2, axis=1)
            delta = np.sum(self.weight*tangent*residual, axis=1) / (denom + .06)
            widths = np.clip(widths + np.clip(delta, -2.0, 2.0), 10., 30.)
            if update_weights:
                self.weight = _responsibility(residual, cutoff)
        return widths, kernel, signal, interpolation, design, factor, coeff, residual

    def calibrate(self, fit, iteration):
        _, _, signal, interpolation, design, factor, coeff, residual = fit
        n = self.channels
        size = 2*n
        eye = np.eye(n)
        common_hessian = 0.
        common_rhs = 0.
        systems = []
        for index, rows in enumerate(self.segments):
            beta = coeff[rows]
            source = np.einsum('bmc,bc->bm', signal[rows], beta[:, :3])
            gain_factor = (source + beta[:, 3, None]) / self.profile
            pickup_factor = np.broadcast_to(beta[:, 4, None] / self.profile, gain_factor.shape)
            field_factor = np.einsum('bmc,bc->bm', interpolation[rows], beta[:, :3])
            field_factor *= self.gain[index] / self.profile
            jacobian = np.concatenate((gain_factor[..., None]*eye, pickup_factor[..., None]*eye,
                                       field_factor[..., None]), axis=-1)
            weight = self.weight[rows]
            jacobian = _project(design[rows], weight, factor[rows], jacobian)
            white = (jacobian*np.sqrt(weight)[..., None]).reshape(-1, size+1)
            normal = white.T @ white
            rhs = jacobian.reshape(-1, size+1).T @ (weight*residual[rows]).ravel()

            # Mean gain and the mean and scale of the pickup fix the gauges.
            typical = max(np.median(normal.diagonal()[:n]), 1.)
            regularizer = np.r_[np.full(n, 9. + .008*typical), np.full(n, 1. + .004*typical)]
            normal[:size, :size] += np.diag(regularizer)
            normal[:n, :n] += typical/n
            normal[n:size, n:size] += typical/n * (1 + np.outer(self.pickup[index], self.pickup[index]))
            log_gain = np.log(self.gain[index])
            rhs[:n] -= 9. * (log_gain-log_gain.mean()) / self.gain[index]
            fitted = np.linalg.solve(normal[:size, :size], np.column_stack((rhs[:size], normal[:size, size])))
            common_hessian += normal[size, size] - normal[size, :size] @ fitted[:, 1]
            common_rhs += rhs[size] - normal[size, :size] @ fitted[:, 0]
            systems.append(fitted)
        step = np.clip(common_rhs / (common_hessian + 25.), -.18, .18)
        blend = np.clip(self.blend + .85*step, 0., 1.)
        for index, fitted in enumerate(systems):
            change = fitted[:, 0] - fitted[:, 1]*(blend-self.blend)/.85
            gain = self.gain[index] + .85*np.clip(change[:n], -.18, .18)
            gain = np.clip(gain, .50, 1.72)
            self.gain[index] = gain/gain.mean()
            pickup = self.pickup[index] + .85*np.clip(change[n:], -.55, .55)
            pickup -= pickup.mean()
            self.pickup[index] = pickup / max(pickup.std(), 1e-10)
        self.blend = blend

    def noise_range(self, signal, coeff):
        clean = np.einsum('bmc,bc->bm', signal, coeff[:, :3])
        fraction = 1 / np.maximum(clean.std(axis=1), 1e-8)
        left, right = np.quantile(fraction, [.12, .88])
        extra = (right-left)*.18 + .013
        lower, upper = max(.115, left-extra), min(.41, right+extra)
        if lower < upper:
            self.fractions = (lower, upper)

    def run(self):
        # Begin with forgiving residual weights while the sensor calibration
        # and the spatial location are still uncertain.
        for iteration in range(13):
            physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
            centres, widths, _ = self.search(physical, assignment=iteration >= 8)
            cutoff = max(3.85, 5.5 - .23*iteration)
            fit = self.fit(centres, widths, 3, cutoff)
            self.calibrate(fit, iteration)
            if iteration >= 4:
                self.noise_range(fit[2], fit[6])

        physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
        centres, widths, _ = self.search(physical, assignment=True)
        fit = self.fit(centres, widths, 6, 3.8)
        kernel, coeff = fit[1], fit[6]
        moment = coeff[:, :3] * self.scale[:, None]
        norm = np.linalg.norm(moment, axis=1)
        moment *= (np.clip(norm, .60, 1.60) / np.maximum(norm, 1e-15))[:, None]
        moment[norm < 1e-15] = (.60, 0., 0.)
        return kernel[..., None] * moment[:, None, :]


def _signal_covariance(field):
    centred = field - field.mean(axis=1, keepdims=True)
    return centred.transpose(0, 2, 1) @ centred / field.shape[1]


def _linear_fit(design, weight, data):
    weighted = design.transpose(0, 2, 1) * weight[:, None, :]
    normal = weighted @ design
    diagonal = np.arange(normal.shape[-1])
    normal[:, diagonal, diagonal] += 1e-8 * (1 + normal[:, diagonal, diagonal])
    inv = np.linalg.inv(normal)
    coeff = (inv @ (weighted @ data[..., None]))[..., 0]
    return inv, coeff, data - (design @ coeff[..., None])[..., 0]


def _project(design, weight, inverse, values):
    return values - design @ (inverse @ ((design.transpose(0, 2, 1) * weight[:, None]) @ values))
PY
python3 smoke.py
