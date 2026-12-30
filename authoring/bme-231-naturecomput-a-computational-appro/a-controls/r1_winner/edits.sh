set -eu
cp /data/shared/benchmarks/bme-bench/easy-pool/bme-231-naturecomput-a-computational-appro__round-1/environment/column.py .
mkdir -p tmp
head -c 2660 column.py > tmp/column.fixed
cat > tmp/column.helpers <<'PY'


import numpy as np
from threadpoolctl import threadpool_limits


_CLEAR = -np.expm1(-2.5 / 12.)


def _boundary(state, settings):
    e, i, w = settings
    return (e, i, .82 * state[2] + .18 * w), True


def _tick(state, available, active, theta, drive, use, refill):
    e = state[0]
    following = advance(state, theta, drive - .12 * (1. - available) * e)
    released = -available * np.expm1(-.0025 * use * e)
    cleared = active * _CLEAR
    refilled = (1. - available - active) * refill
    return following, available - released + refilled, active + released - cleared


def _condition(theta, initial, drive, use, refill, gain=None):
    # Leading axes can include parameter perturbations for differentiation.
    state = tuple(np.moveaxis(initial[..., 0, :], -1, 0))
    available = np.ones_like(state[0])
    active = np.zeros_like(available)
    epochs, ticks = drive.shape[-2:]
    if gain is not None:
        signals = np.empty(gain.shape + (epochs, ticks // 2, 2))
    for epoch in range(epochs):
        if epoch:
            state = _boundary(state, np.moveaxis(initial[..., epoch, :], -1, 0))[0]
        for tick in range(ticks):
            state, available, active = _tick(
                state, available, active, theta, drive[..., epoch, tick], use, refill)
            if gain is not None and tick % 2:
                signals[..., epoch, tick // 2, 0] = gain * np.log1p(state[0])
                signals[..., epoch, tick // 2, 1] = gain * np.log1p(state[1])
    if gain is not None:
        return signals
    return state, available, active


class _Fit:
    def __init__(self, batch, subjects):
        self.mean = batch['mean'][subjects, None, :]
        self.spread = batch['spread'][subjects, None, :]
        self.initial = batch['initial'][subjects]
        self.drive = batch['drive'][subjects]
        self.use = batch['use'][subjects]
        self.refill = -np.expm1(-2.5 / batch['recovery'][subjects])
        b, n, r, m = self.drive.shape[:3] + (self.drive.shape[3] // 2,)
        self.shape = b, n, r, m
        self.pairs = n // 2

        color = batch['color'][subjects]
        whiten = np.linalg.inv(color)
        self.sensor = whiten @ batch['sensor'][subjects]
        obs = batch['obs'][subjects]
        self.observed = np.isfinite(obs).all(axis=-1)
        self.obs = np.einsum('bnrij,bnrmj->bnrmi', whiten,
                             np.where(self.observed[..., None], obs, 0.))
        self.leak = batch['leak'][subjects][..., None]
        self.partner = np.arange(n) ^ 1
        self.trend = np.stack((np.ones(m), np.linspace(-1., 1., m)), axis=-1)
        self.noise_precision = (batch['drift'][subjects, None] *
                                np.array([1.6, .95])) ** -2

        q = float(batch['nugget'])
        basis = batch['basis'][subjects]
        # The inverse spatial covariance is a diagonal term minus a low-rank term.
        values, vectors = np.linalg.eigh(basis.transpose(0, 2, 1) @ basis)
        values = np.maximum(values, 0.)
        factor = np.sqrt((1. - q*q) / (q*q + (1. - q*q) * values)) / q
        u = (basis @ vectors) * factor[:, None, :]
        self.u = (u[:, :, None, None, :] * np.eye(5)[None, None, :, :, None]
                  ).reshape(b, self.pairs, 10, -1)
        self.pinv = q ** -2

    def fields(self, z):
        return self.mean + self.spread * np.tanh(.7 * z[..., :4])

    def signals(self, z, differentiate):
        gain = 1. + .20 * np.tanh(.7 * z[..., 4])
        theta = self.fields(z)
        if not differentiate:
            return _condition(np.moveaxis(theta, -1, 0), self.initial, self.drive,
                              self.use, self.refill, gain)
        # Site-local dynamics allow every region's derivative to share each roll-out.
        eps = 2.e-5
        shifted = theta[None] + eps * np.eye(4)[:, None, None, :]
        all_theta = np.concatenate((theta[None], shifted), axis=0)
        signals = _condition(np.moveaxis(all_theta, -1, 0), self.initial, self.drive,
                             self.use, self.refill, np.broadcast_to(gain, all_theta.shape[:-1]))
        scale = .7 * self.spread * (1. - np.tanh(.7 * z[..., :4]) ** 2)
        local = np.moveaxis((signals[1:] - signals[0]) / eps, 0, -1)
        local *= scale[:, :, None, None, None, :]
        dg = .14 * (1. - np.tanh(.7 * z[..., 4]) ** 2) / gain
        return signals[0], np.concatenate(
            (local, (signals[0] * dg[..., None, None, None])[..., None]), axis=-1)

    def residual(self, signals, nuisance):
        mixed = (1. - self.leak) * signals + self.leak * signals[:, self.partner]
        pred = np.einsum('bnrij,bnrmj->bnrmi', self.sensor, mixed)
        error = pred - self.obs + np.einsum('mt,bnrit->bnrmi', self.trend, nuisance)
        return np.where(self.observed[..., None], error, 0.)

    def jacobian(self, local):
        b, n, r, m = self.shape
        first = (1. - self.leak)[..., None] * local
        second = self.leak[..., None] * local[:, self.partner]
        first = np.einsum('bnrij,bnrmjk->bnrmik', self.sensor, first)
        second = np.einsum('bnrij,bnrmjk->bnrmik', self.sensor, second)
        jac = np.concatenate((first[:, ::2], first[:, 1::2]), axis=-1)
        jac[:, :, ..., 5:] = second[:, ::2]
        other = np.concatenate((second[:, 1::2], first[:, 1::2]), axis=-1)
        return np.stack((jac, other), axis=2).reshape(b, n, r, m, 2, 10)

    def prior(self, z):
        flat = z.reshape(z.shape[0], self.pairs, 10)
        combined = np.einsum('bpik,bpi->bk', self.u, flat)
        grad = self.pinv * flat - np.einsum('bpik,bk->bpi', self.u, combined)
        return .5 * np.sum(flat * grad, axis=(1, 2)), grad

    def likelihood(self, residual, sigma):
        sq = residual ** 2
        narrow = np.log(.945 / sigma) - .5 / sigma**2 * sq
        broad_var = 99. + sigma**2
        broad = np.log(.055 / np.sqrt(broad_var)) - .5 / broad_var * sq
        total = np.logaddexp(narrow, broad)
        weight = np.exp(narrow - total)
        weight = weight / sigma**2 + (1. - weight) / broad_var
        return -np.sum(total, axis=(1, 2, 3, 4)), weight * self.observed[..., None]

    def objective(self, z, nuisance, residual, sigma):
        noise = .5 * np.sum(nuisance**2 * self.noise_precision[:, None, None, None, :],
                            axis=(1, 2, 3, 4))
        return self.likelihood(residual, sigma)[0] + self.prior(z)[0] + noise

    def linearize(self, z, nuisance, residual, jac, sigma):
        b, n, r, m = self.shape
        _, weight = self.likelihood(residual, sigma)
        weight = weight.swapaxes(3, 4)[..., None]
        error = residual.swapaxes(3, 4)[..., None]
        jac = jac.swapaxes(3, 4)
        transpose = jac.swapaxes(-1, -2)
        design = self.trend
        weighted_design = weight * design
        h_noise = design.T @ weighted_design
        diagonal = np.arange(2)
        h_noise[..., diagonal, diagonal] += self.noise_precision[:, None, None, None, :]
        g_noise = (design.T @ (weight * error)
                   + (nuisance * self.noise_precision[:, None, None, None, :])[..., None])
        cross = transpose @ weighted_design
        h = transpose @ (weight * jac)
        g = transpose @ (weight * error)
        # Eliminate the baseline terms separately for each detector, epoch and channel.
        solve_noise = np.linalg.solve(h_noise, np.concatenate(
            (cross.swapaxes(-1, -2), g_noise), axis=-1))
        h -= cross @ solve_noise[..., :10]
        g -= cross @ solve_noise[..., 10:]
        h = h.reshape(b, n//2, 2, r, 2, 10, 10).sum(axis=(2, 3, 4))
        g = g.reshape(b, n//2, 2, r, 2, 10).sum(axis=(2, 3, 4))
        g += self.prior(z)[1]
        return h, g, solve_noise

    def direction(self, h, g, noise, damping):
        b, n, r, _ = self.shape
        diag = np.arange(10)
        regularized = h.copy()
        regularized[..., diag, diag] += (self.pinv +
            damping[:, None, None] * (1. + np.maximum(h[..., diag, diag], 0.)))
        local = np.linalg.solve(regularized, np.concatenate((self.u, -g[..., None]), axis=-1))
        low_rank, direct = local[..., :-1], local[..., -1]
        u = self.u.reshape(b, n*5, -1)
        ut = u.swapaxes(-1, -2)
        low = low_rank.reshape(b, n*5, -1)
        system = np.eye(u.shape[-1]) - ut @ low
        correction = np.linalg.solve(system, ut @ direct.reshape(b, n*5, 1))
        dz = (direct + (low_rank @ correction[:, None])[..., 0])
        dn = -(noise[..., 10:] + noise[..., :10] @ dz[:, :, None, None, None, :, None]
               .reshape(b, n//2, 1, 1, 1, 10, 1)) if False else None
        expanded = np.repeat(dz, 2, axis=1)[:, :, None, None, :, None]
        dn = -(noise[..., 10:] + noise[..., :10] @ expanded)[..., 0]
        return dz.reshape(b, n, 5), dn

    def solve(self):
        b, n, r, _ = self.shape
        z = np.zeros((b, n, 5))
        nuisance = np.zeros((b, n, r, 2, 2))
        if not self.observed.any():
            self.signals(z, False)
            return self.fields(z)
        damping = np.full(b, .03)
        for iteration in range(36):
            sigma = 2.5 if iteration < 5 else 1.5 if iteration < 10 else 1.
            if iteration in (5, 10):
                damping = np.clip(damping, .003, .1)
            signal, local = self.signals(z, True)
            error = self.residual(signal, nuisance)
            cost = self.objective(z, nuisance, error, sigma)
            h, g, base = self.linearize(z, nuisance, error, self.jacobian(local), sigma)
            active = np.ones(b, dtype=bool)
            change = np.zeros(b)
            for _ in range(5):
                dz, dn = self.direction(h, g, base, damping)
                scale = np.minimum(1., 1.1 / np.maximum(1.e-12, np.max(abs(dz), axis=(1, 2))))
                dz *= scale[:, None, None]
                dn *= scale[:, None, None, None, None]
                candidate = z + dz
                new_noise = nuisance + dn
                candidate_error = self.residual(self.signals(candidate, False), new_noise)
                new_cost = self.objective(candidate, new_noise, candidate_error, sigma)
                accept = active & (new_cost < cost)
                z[accept] = candidate[accept]
                nuisance[accept] = new_noise[accept]
                change[accept] = (cost - new_cost)[accept]
                damping[accept] = np.maximum(1.e-6, .4 * damping[accept])
                active &= ~accept
                if not active.any():
                    break
                damping[active] *= 5.
                active &= np.max(abs(dz), axis=(1, 2)) > 1.e-5
                if not active.any():
                    break
            if iteration >= 16 and np.all(change < .002):
                break
        return self.fields(z)


def identify(batch):
    """Fit regional fields and acquisition nuisance terms to all recorded frames."""
    subjects, regions = batch['basis'].shape[:2]
    result = np.empty((subjects, regions, 4), dtype=np.float64)
    with threadpool_limits(limits=1, user_api='blas'):
        for first in range(0, subjects, 12):
            selected = slice(first, first + 12)
            result[selected] = _Fit(batch, selected).solve()
    return result
PY
cat tmp/column.fixed tmp/column.helpers > column.py
cat > network.py <<'PY'
"""Regional population coupling port."""
import numpy as np

import column


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run both arms from the conditioned state at tract reconnection."""
    subjects, regions, steps = batch['sham'].shape
    out = np.empty((subjects, regions, 2, steps, 3), dtype=np.float64)
    sources = np.arange(regions)[None, None, :]
    for first in range(0, subjects, 16):
        selected = slice(first, first + 16)
        use = batch['use'][selected]
        refill = -np.expm1(-2.5 / batch['recovery'][selected])
        params = np.moveaxis(theta[selected], -1, 0)
        state, available, active = column._condition(
            params, batch['initial'][selected], batch['drive'][selected], use, refill)
        state = column._boundary(state, np.moveaxis(batch['start'][selected], -1, 0))[0]
        state = tuple(np.broadcast_to(component[..., None], component.shape + (2,))
                      for component in state)
        available = available[..., None]
        active = active[..., None]
        params = params[..., None]
        weights = batch['weight'][selected]
        delays = batch['lag'][selected]
        inputs = np.stack((batch['sham'][selected], batch['probe'][selected]), axis=-1)
        history = np.empty((use.shape[0], steps, regions, 2))
        subject_index = np.arange(use.shape[0])[:, None, None]
        history[:, 0] = available * state[0]
        for tick in range(steps):
            emission = np.maximum(0, tick - delays)
            sent = history[subject_index, emission, sources]
            arriving = np.einsum('bts,btsa->bta', weights, sent)
            state, available, active = column._tick(
                state, available, active, params, inputs[:, :, tick] + arriving,
                use[..., None], refill[..., None])
            out[selected, :, :, tick, :] = np.stack(state, axis=-1)
            if tick + 1 < steps:
                history[:, tick + 1] = available * state[0]
    return out
PY
python3 - <<'PY'
p='column.py'
s=open(p).read().replace('return (e, i, .82 * state[2] + .18 * w), True','return e, i, .82 * state[2] + .18 * w').replace('np.moveaxis(initial[..., epoch, :], -1, 0))[0]', 'np.moveaxis(initial[..., epoch, :], -1, 0))')
s=s.replace('        jac = np.concatenate((first[:, ::2], first[:, 1::2]), axis=-1)\n        jac[:, :, ..., 5:] = second[:, ::2]','        jac = np.concatenate((first[:, ::2], second[:, ::2]), axis=-1)')
s=s.replace('        dn = -(noise[..., 10:] + noise[..., :10] @ dz[:, :, None, None, None, :, None]\n               .reshape(b, n//2, 1, 1, 1, 10, 1)) if False else None\n','').replace('        b, n, r, _ = self.shape\n        diag', '        b, n, _, _ = self.shape\n        diag')
open(p,'w').write(s)
p='network.py'; s=open(p).read().replace("np.moveaxis(batch['start'][selected], -1, 0))[0]", "np.moveaxis(batch['start'][selected], -1, 0))");open(p,'w').write(s)
PY
mkdir -p tmp/cortex_anneal
sed -e 's/range(36)/range(60)/' -e 's/sigma = 2.5 if iteration < 5 else 1.5 if iteration < 10 else 1./sigma = 10. if iteration < 8 else 5. if iteration < 16 else 2.5 if iteration < 24 else 1.5 if iteration < 32 else 1./' -e 's/iteration in (5, 10)/iteration in (8, 16, 24, 32)/' -e 's/iteration >= 16/iteration >= 40/' column.py >tmp/cortex_anneal/column.py
cp network.py tmp/cortex_anneal
mkdir -p tmp/cortex_warm
cp tmp/cortex_anneal/{column,network}.py tmp/cortex_warm
python3 - <<'PY'
p='tmp/cortex_warm/column.py'
s=open(p).read().replace('        self.shape = b, n, r, m','        self.shape = b, n, r, m\n        self.time_weight = 1.')
s=s.replace('return -np.sum(total, axis=(1, 2, 3, 4)), weight * self.observed[..., None]','return -np.sum(total * self.time_weight, axis=(1, 2, 3, 4)), weight * self.observed[..., None] * self.time_weight')
s=s.replace('            if iteration in (8, 16, 24, 32):','            self.time_weight = np.exp(-np.arange(self.shape[-1])[None, None, None, :, None] * max(0., .18 - .009 * iteration))\n            if iteration in (8, 16, 24, 32):')
open(p,'w').write(s)
PY
cp tmp/cortex_warm/column.py column.py
python3 - <<'PY'
p='column.py'
s=open(p).read()
s=s.replace('    def fields(self, z):\n        return self.mean + self.spread * np.tanh(.7 * z[..., :4])','    def fields(self, z, selected=slice(None)):\n        return self.mean[selected] + self.spread[selected] * np.tanh(.7 * z[..., :4])')
s=s.replace('    def signals(self, z, differentiate):\n        gain', '    def signals(self, z, differentiate, selected=slice(None)):\n        gain')
s=s.replace('        theta = self.fields(z)\n        if not differentiate:\n            return _condition(np.moveaxis(theta, -1, 0), self.initial, self.drive,\n                              self.use, self.refill, gain)', '        theta = self.fields(z, selected)\n        if not differentiate:\n            return _condition(np.moveaxis(theta, -1, 0), self.initial[selected],\n                              self.drive[selected], self.use[selected], self.refill[selected], gain)')
s=s.replace('        for iteration in range(60):\n            sigma = 10. if iteration < 8 else 5. if iteration < 16 else 2.5 if iteration < 24 else 1.5 if iteration < 32 else 1.\n            self.time_weight = np.exp(-np.arange(self.shape[-1])[None, None, None, :, None] * max(0., .18 - .009 * iteration))','        # Begin with a smoother loss and emphasize the early transient, where\n        # recurrent prediction errors have had less time to accumulate.\n        frames = np.arange(self.shape[-1])[None, None, None, :, None]\n        widths = (10., 5., 2.5, 1.5, 1.)\n        for iteration in range(60):\n            sigma = widths[min(iteration // 8, len(widths) - 1)]\n            self.time_weight = np.exp(-frames * max(0., .18 - .009 * iteration))')
s=s.replace('            change = np.zeros(b)\n            for _ in range(5):', '            change = np.zeros(b)\n            trial_signal = signal.copy()\n            for _ in range(5):')
s=s.replace('                candidate_error = self.residual(self.signals(candidate, False), new_noise)','                selected = np.flatnonzero(active)\n                trial_signal[selected] = self.signals(candidate[selected], False, selected)\n                candidate_error = self.residual(trial_signal, new_noise)')
open(p,'w').write(s)
PY
mkdir -p tmp/cortex_spatial; cp column.py network.py tmp/cortex_spatial/
python3 - <<'PY'
p='tmp/cortex_spatial/column.py'
s=open(p).read().replace('        factor = np.sqrt((1. - q*q) / (q*q + (1. - q*q) * values)) / q\n        u = (basis @ vectors) * factor[:, None, :]\n        self.u = (u[:, :, None, None, :] * np.eye(5)[None, None, :, :, None]\n                  ).reshape(b, self.pairs, 10, -1)\n        self.pinv = q ** -2', '''        self.spatial_parts = q, values, basis @ vectors
        self.spatial_prior(1.)

    def spatial_prior(self, ratio):
        q, values, projected_basis = self.spatial_parts
        b = values.shape[0]
        residual = (q * ratio) ** 2
        factor = np.sqrt((1. - q*q) / (residual + (1. - q*q) * values) / residual)
        u = projected_basis * factor[:, None, :]
        self.u = (u[:, :, None, None, :] * np.eye(5)[None, None, :, :, None]
                  ).reshape(b, self.pairs, 10, -1)
        self.pinv = 1. / residual''').replace('            sigma = widths', '            self.spatial_prior(min(1., .25 + .025 * iteration))\n            sigma = widths')
open(p,'w').write(s)
PY
mkdir -p tmp/cortex_combo; cp network.py tmp/cortex_combo/
sed -e 's/\.18 - \.009 \* iteration/.33 - .014 * iteration/' -e 's/range(60)/range(72)/' tmp/cortex_spatial/column.py >tmp/cortex_combo/column.py
cp tmp/cortex_combo/column.py column.py
python3 - <<'PY'
p='column.py'
s=open(p).read()
s=s.replace('        b, n, r, m = self.drive.shape[:3] + (self.drive.shape[3] // 2,)', '        b, n, r, ticks = self.drive.shape\n        m = ticks // 2')
s=s.replace('        return -np.sum(total * self.time_weight, axis=(1, 2, 3, 4)), weight * self.observed[..., None] * self.time_weight', '        cost = -np.sum(total * self.time_weight, axis=(1, 2, 3, 4))\n        return cost, weight * self.observed[..., None] * self.time_weight')
s=s.replace('        b, n, r, m = self.shape\n        _, weight', '        b, n, r, _ = self.shape\n        _, weight')
s=s.replace('        local = np.linalg.solve(regularized, np.concatenate((self.u, -g[..., None]), axis=-1))', '        # The observations couple only partners. Solve each pair block, then\n        # apply the low-rank correction that couples the spatial fields.\n        local = np.linalg.solve(regularized, np.concatenate((self.u, -g[..., None]), axis=-1))')
s=s.replace('        # recurrent prediction errors have had less time to accumulate.', '        # recurrent prediction errors have had less time to accumulate.\n        # Initially favor the coherent spatial modes, then restore the stated\n        # nugget, frame weights, and mixture likelihood for the final fit.')
s=s.replace('            self.spatial_prior(min(1., .25 + .025 * iteration))', '            if iteration <= 30:\n                self.spatial_prior(min(1., .25 + .025 * iteration))')
open(p,'w').write(s)
PY
mkdir -p tmp/cortex_retry; cp column.py network.py tmp/cortex_retry/
python3 - <<'PY'
p='tmp/cortex_retry/column.py'
s=open(p).read()
s=s.replace('    def solve(self):\n        b, n, r, _ = self.shape\n        z = np.zeros((b, n, 5))', '''    def solve(self, initial=None):
        b, n, r, _ = self.shape
        z = np.zeros((b, n, 5)) if initial is None else initial.copy()''')
s=s.replace('            return self.fields(z)\n        damping', '            return z, np.zeros(b), np.zeros(b)\n        damping')
s=s.replace('        widths = (10., 5., 2.5, 1.5, 1.)\n        for iteration in range(72):', '''        widths = (10., 5., 2.5, 1.5, 1.) if initial is None else (5., 3., 2., 1.4, 1.)
        for iteration in range(72 if initial is None else 56):''')
s=s.replace('            self.time_weight = np.exp(-frames * max(0., .33 - .014 * iteration))','            focus = .33 if initial is None else .16\n            self.time_weight = np.exp(-frames * max(0., focus - .014 * iteration))')
s=s.replace('        return self.fields(z)\n\n\ndef identify', '''        error = self.residual(self.signals(z, False), nuisance)
        cost = self.objective(z, nuisance, error, 1.)
        likelihood, _ = self.likelihood(error, 1.)
        frames = self.observed.sum(axis=(1, 2, 3))
        empty, _ = self.likelihood(np.zeros_like(error), 1.)
        excess = (likelihood - empty) / np.maximum(1, 2 * frames)
        return z, cost, excess


def identify''')
s=s.replace('            result[selected] = _Fit(batch, selected).solve()', '''            fit = _Fit(batch, selected)
            z, cost, excess = fit.solve()
            if subjects >= 12:
                retry = np.argsort(-excess)[:3]
                retry = retry[excess[retry] > .85]
                if retry.size:
                    _, eig, basis = fit.spatial_parts
                    basis = basis[retry]
                    r = (basis.transpose(0, 2, 1) @ z[retry])
                    projection = basis @ (r / np.maximum(1.e-12, eig[retry, :, None]))
                    candidate, next_cost, _ = _Fit(batch, first + retry).solve(projection)
                    better = next_cost < cost[retry]
                    z[retry[better]] = candidate[better]
            result[selected] = fit.fields(z)''')
open(p,'w').write(s)
PY
cp tmp/cortex_retry/column.py column.py
python3 - <<'PY'
p='column.py'
s=open(p).read()
s=s.replace('        widths = (10., 5., 2.5, 1.5, 1.) if initial is None else (5., 3., 2., 1.4, 1.)\n        for iteration in range(72 if initial is None else 56):','        widths = (10., 5., 2.5, 1.5, 1.) if initial is None else (5., 3., 2., 1.4, 1.)\n        focus = .33 if initial is None else .16\n        for iteration in range(72 if initial is None else 56):')
s=s.replace('            focus = .33 if initial is None else .16\n','')
s=s.replace('        frames = self.observed.sum(axis=(1, 2, 3))\n        empty, _ = self.likelihood(np.zeros_like(error), 1.)\n        excess = (likelihood - empty) / np.maximum(1, 2 * frames)', '        observed_frames = self.observed.sum(axis=(1, 2, 3))\n        zero_error, _ = self.likelihood(np.zeros_like(error), 1.)\n        excess = (likelihood - zero_error) / np.maximum(1, 2 * observed_frames)')
s=s.replace('''            if subjects >= 12:
                retry = np.argsort(-excess)[:3]
                retry = retry[excess[retry] > .85]
                if retry.size:
                    _, eig, basis = fit.spatial_parts
                    basis = basis[retry]
                    r = (basis.transpose(0, 2, 1) @ z[retry])
                    projection = basis @ (r / np.maximum(1.e-12, eig[retry, :, None]))
                    candidate, next_cost, _ = _Fit(batch, first + retry).solve(projection)
                    better = next_cost < cost[retry]
                    z[retry[better]] = candidate[better]''','''            # For the poorest fits, restart from the coherent spatial estimate
            # and retain the solution with the lower full posterior cost.
            retry = np.argsort(-excess, kind='stable')[:max(1, len(excess) // 4)]
            retry = retry[excess[retry] > .85]
            if retry.size:
                _, eigenvalues, modes = fit.spatial_parts
                modes = modes[retry]
                coordinates = modes.transpose(0, 2, 1) @ z[retry]
                projection = modes @ (coordinates / np.maximum(1.e-12, eigenvalues[retry, :, None]))
                candidate, candidate_cost, _ = _Fit(batch, first + retry).solve(projection)
                better = candidate_cost < cost[retry]
                z[retry[better]] = candidate[better]''')
open(p,'w').write(s)
PY
test $(wc -c < column.py) = 16438
test $(wc -c < network.py) = 2122
cmp -n 2660 tmp/column.fixed column.py
