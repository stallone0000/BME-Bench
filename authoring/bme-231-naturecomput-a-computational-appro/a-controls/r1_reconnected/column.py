"""Local cortical column. Public units are Hz, ms and pA."""
import numpy
from scipy import special as sp_spec

P_e = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
        0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
P_i = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
        0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]


def get_fluct_regime_vars(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i, g_L, C_m, E_L, N_tot, p_connect_e, p_connect_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_connect_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_connect_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = numpy.sqrt(fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m)) + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m)))
    T_V_numerator = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_denominator = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    T_V = T_V_numerator / T_V_denominator
    return (mu_V, sigma_V, T_V)


def threshold_func(muV, sigmaV, TvN, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9):
    muV0, DmuV0 = (-60.0, 10.0)
    sV0, DsV0 = (4.0, 6.0)
    TvN0, DTvN0 = (0.5, 1.0)
    V = (muV - muV0) / DmuV0
    S = (sigmaV - sV0) / DsV0
    T = (TvN - TvN0) / DTvN0
    return P0 + P1 * V + P2 * S + P3 * T + P4 * V ** 2 + P5 * S ** 2 + P6 * T ** 2 + P7 * V * S + P8 * V * T + P9 * S * T


def estimate_firing_rate(muV, sigmaV, Tv, Vthre):
    return sp_spec.erfc((Vthre - muV) / (numpy.sqrt(2) * sigmaV)) / (2 * Tv)

def TF(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = get_fluct_regime_vars(
        fe, fi, fe_ext, 0., W, 1.5, tau_e, 0., 5., tau_i, -80.,
        10., 200., E_L, 10000, 0.05, 0.05, 0.2, 400, 0)
    V_thre = threshold_func(mu_V, sigma_V, T_V*10./200., *P)
    V_thre *= 1e3
    return estimate_firing_rate(mu_V, sigma_V, T_V, V_thre)


def advance(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW

import numpy as np
from threadpoolctl import threadpool_limits


_CLEAR = -np.expm1(-2.5 / 12.)


def _boundary(state, settings):
    e, i, w = settings
    return e, i, .82 * state[2] + .18 * w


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
            state = _boundary(state, np.moveaxis(initial[..., epoch, :], -1, 0))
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
        b, n, r, ticks = self.drive.shape
        m = ticks // 2
        self.shape = b, n, r, m
        self.time_weight = 1.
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
        self.spatial_parts = q, values, basis @ vectors
        self.spatial_prior(1.)

    def spatial_prior(self, ratio):
        q, values, projected_basis = self.spatial_parts
        b = values.shape[0]
        residual = (q * ratio) ** 2
        factor = np.sqrt((1. - q*q) / (residual + (1. - q*q) * values) / residual)
        u = projected_basis * factor[:, None, :]
        self.u = (u[:, :, None, None, :] * np.eye(5)[None, None, :, :, None]
                  ).reshape(b, self.pairs, 10, -1)
        self.pinv = 1. / residual

    def fields(self, z, selected=slice(None)):
        return self.mean[selected] + self.spread[selected] * np.tanh(.7 * z[..., :4])

    def signals(self, z, differentiate, selected=slice(None)):
        gain = 1. + .20 * np.tanh(.7 * z[..., 4])
        theta = self.fields(z, selected)
        if not differentiate:
            return _condition(np.moveaxis(theta, -1, 0), self.initial[selected],
                              self.drive[selected], self.use[selected], self.refill[selected], gain)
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
        jac = np.concatenate((first[:, ::2], second[:, ::2]), axis=-1)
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
        cost = -np.sum(total * self.time_weight, axis=(1, 2, 3, 4))
        return cost, weight * self.observed[..., None] * self.time_weight

    def objective(self, z, nuisance, residual, sigma):
        noise = .5 * np.sum(nuisance**2 * self.noise_precision[:, None, None, None, :],
                            axis=(1, 2, 3, 4))
        return self.likelihood(residual, sigma)[0] + self.prior(z)[0] + noise

    def linearize(self, z, nuisance, residual, jac, sigma):
        b, n, r, _ = self.shape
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
        b, n, _, _ = self.shape
        diag = np.arange(10)
        regularized = h.copy()
        regularized[..., diag, diag] += (self.pinv +
            damping[:, None, None] * (1. + np.maximum(h[..., diag, diag], 0.)))
        # The observations couple only partners. Solve each pair block, then
        # apply the low-rank correction that couples the spatial fields.
        local = np.linalg.solve(regularized, np.concatenate((self.u, -g[..., None]), axis=-1))
        low_rank, direct = local[..., :-1], local[..., -1]
        u = self.u.reshape(b, n*5, -1)
        ut = u.swapaxes(-1, -2)
        low = low_rank.reshape(b, n*5, -1)
        system = np.eye(u.shape[-1]) - ut @ low
        correction = np.linalg.solve(system, ut @ direct.reshape(b, n*5, 1))
        dz = (direct + (low_rank @ correction[:, None])[..., 0])
        expanded = np.repeat(dz, 2, axis=1)[:, :, None, None, :, None]
        dn = -(noise[..., 10:] + noise[..., :10] @ expanded)[..., 0]
        return dz.reshape(b, n, 5), dn

    def solve(self, initial=None):
        b, n, r, _ = self.shape
        z = np.zeros((b, n, 5)) if initial is None else initial.copy()
        nuisance = np.zeros((b, n, r, 2, 2))
        if not self.observed.any():
            self.signals(z, False)
            return z, np.zeros(b), np.zeros(b)
        damping = np.full(b, .03)
        # Begin with a smoother loss and emphasize the early transient, where
        # recurrent prediction errors have had less time to accumulate.
        # Initially favor the coherent spatial modes, then restore the stated
        # nugget, frame weights, and mixture likelihood for the final fit.
        frames = np.arange(self.shape[-1])[None, None, None, :, None]
        widths = (10., 5., 2.5, 1.5, 1.) if initial is None else (5., 3., 2., 1.4, 1.)
        focus = .33 if initial is None else .16
        for iteration in range(72 if initial is None else 56):
            if iteration <= 30:
                self.spatial_prior(min(1., .25 + .025 * iteration))
            sigma = widths[min(iteration // 8, len(widths) - 1)]
            self.time_weight = np.exp(-frames * max(0., focus - .014 * iteration))
            if iteration in (8, 16, 24, 32):
                damping = np.clip(damping, .003, .1)
            signal, local = self.signals(z, True)
            error = self.residual(signal, nuisance)
            cost = self.objective(z, nuisance, error, sigma)
            h, g, base = self.linearize(z, nuisance, error, self.jacobian(local), sigma)
            active = np.ones(b, dtype=bool)
            change = np.zeros(b)
            trial_signal = signal.copy()
            for _ in range(5):
                dz, dn = self.direction(h, g, base, damping)
                scale = np.minimum(1., 1.1 / np.maximum(1.e-12, np.max(abs(dz), axis=(1, 2))))
                dz *= scale[:, None, None]
                dn *= scale[:, None, None, None, None]
                candidate = z + dz
                new_noise = nuisance + dn
                selected = np.flatnonzero(active)
                trial_signal[selected] = self.signals(candidate[selected], False, selected)
                candidate_error = self.residual(trial_signal, new_noise)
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
            if iteration >= 40 and np.all(change < .002):
                break
        error = self.residual(self.signals(z, False), nuisance)
        cost = self.objective(z, nuisance, error, 1.)
        likelihood, _ = self.likelihood(error, 1.)
        observed_frames = self.observed.sum(axis=(1, 2, 3))
        zero_error, _ = self.likelihood(np.zeros_like(error), 1.)
        excess = (likelihood - zero_error) / np.maximum(1, 2 * observed_frames)
        return z, cost, excess


def identify(batch):
    """Fit regional fields and acquisition nuisance terms to all recorded frames."""
    subjects, regions = batch['basis'].shape[:2]
    result = np.empty((subjects, regions, 4), dtype=np.float64)
    with threadpool_limits(limits=1, user_api='blas'):
        for first in range(0, subjects, 12):
            selected = slice(first, first + 12)
            fit = _Fit(batch, selected)
            z, cost, excess = fit.solve()
            # For the poorest fits, restart from the coherent spatial estimate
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
                z[retry[better]] = candidate[better]
            result[selected] = fit.fields(z)
    return result


import numpy as np


def _tick2(state, pools, pars, u, use, refill, regions=None):
    x,y,c,b,t = pools
    effective = pars[0], pars[1]+1.15*(b+t), pars[2], pars[3]
    capture = c*(1-b-t)*(1-np.exp(-.009*state[1]))
    delta = capture-.016*b
    if regions is None:
        c = c-delta.mean(axis=1,keepdims=True)
    else:
        # Follow the unperturbed bath in the simultaneous sensitivity runs.
        c = c-np.repeat(delta.reshape(-1,c.size//regions,regions)[0].mean(1),regions)
    b,t = .991*b+delta,t+.009*b
    e = state[0]
    released = x*(1-np.exp(-.0025*use*e))
    nxt = x-released+(1-x-y)*refill, np.exp(-2.5/12)*y+released,c,b,t
    return advance(state,effective,u-.12*e*(1-x)),nxt


def _conditioning2(d, pars, record):
    # Leading dimension indexes simultaneous parameter perturbations.
    v = d['drive'].reshape(-1,*d['drive'].shape[-2:])
    initial = d['initial'].reshape(-1,v.shape[1],3)
    use = d['use'].ravel()
    refill = 1-np.exp(-2.5/d['recovery'].ravel())
    n = d["use"].shape[1]
    pools = (1.,0.,np.zeros(use.shape),0.,0.)
    logs = []
    for j in range(v.shape[1]):
        x,y,c,b,t = pools
        pools = x,y,c+np.repeat(d['dose'][:,j],n),b,t
        e,i,w = initial[:,j].T
        if j:
            w = .18*w+.82*state[2]
        state = (e,i,w)
        for k,u in enumerate(v[:,j].T):
            state,pools = _tick2(state,pools,pars,u,use,refill,n)
            if record and k%2:
                logs.append(np.stack(state[:2],-1))
    if record:
        return np.log1p(np.stack(logs,2))
    return state[2],pools


