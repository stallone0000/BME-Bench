"""Spatial feature processing."""
import torch as th
import torch.nn as nn
import math


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv, encoder_kv=None):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        if encoder_kv is not None:
            assert encoder_kv.shape[1] == self.n_heads * ch * 2
            ek, ev = encoder_kv.reshape(bs * self.n_heads, ch * 2, -1).split(ch, dim=1)
            k = th.cat([ek, k], dim=-1)
            v = th.cat([ev, v], dim=-1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum("bct,bcs->bts", q * scale, k * scale)  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)



class SpatialBlock(nn.Module):
    # EDIT BELOW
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
        self.width_range = None

    def nuisance(self, segment):
        return np.stack((self.gain[segment], self.pickup[segment]), axis=-1) / self.profile[:, None]

    def search(self, physical, assignment=False, marginal=False):
        """Profile out signed moment and the two nuisance amplitudes on the grid."""
        costs = np.empty((self.events, self.sites))
        widths = np.empty((self.events, self.sites), dtype=np.int8)
        nw = len(self.widths)
        width_costs = np.empty((self.events, self.sites, nw), dtype=np.float32)
        cov = _signal_covariance(physical).astype(np.float32) if self.fractions is not None else None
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
                variance = sum(cov[:, i, j] * moment[i] * moment[j] * (1 if i == j else 2)
                               for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))
                frac = 1 / np.sqrt(np.maximum(variance, 1e-8))
                lo, hi = self.fractions
                ratio = np.maximum(lo/frac, frac/hi)
                loss += np.maximum(power, 1) * (
                    .65*np.maximum(np.log(norm_ratio), 0)**2 + .8*np.maximum(np.log(ratio), 0)**2)
            loss = loss.reshape(len(data), self.sites, nw)
            width_costs[rows] = loss
            if self.width_range is not None:
                loss = loss + self.width_penalty(self.widths)
            best_width = loss.argmin(axis=-1)
            minimum = np.take_along_axis(loss, best_width[..., None], axis=-1)[..., 0]
            if marginal:
                mass = np.sum(np.exp(-.5*(loss-minimum[..., None])), axis=-1)
                costs[rows] = minimum - 2*np.log(mass)
            else:
                costs[rows] = minimum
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
        return centre, self.widths[widths[np.arange(self.events), centre]], costs, width_costs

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

    def calibrate(self, fit):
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

    def update_boundary(self, signal):
        if len(self.segments) != 2:
            return
        candidates = [i for i in (256, 288, 320, 352, 384) if i < self.events-200]
        losses = []
        alternatives = []
        for index in range(2):
            design = np.empty((self.events, self.channels, 5))
            design[..., :3] = signal * (self.gain[index]/self.profile)[None, :, None]
            design[..., 3:] = self.nuisance(index)
            weight = np.ones_like(self.y)
            for cutoff in (8., 6., 5., 4.6):
                _, _, residual = _linear_fit(design, weight, self.y)
                weight = _responsibility(residual, cutoff)
            losses.append(np.minimum(residual**2, 4.6**2).sum(axis=1))
            alternatives.append(weight)
        delta = np.cumsum(losses[0]-losses[1])
        boundary = min(candidates, key=lambda index: delta[index-1])
        old = self.segments[0].stop
        if old != boundary:
            self.segments = (slice(None, boundary), slice(boundary, None))
            affected = slice(min(old, boundary), max(old, boundary))
            self.weight[affected] = alternatives[int(boundary < old)][affected]

    def noise_range(self, signal, coeff):
        clean = np.einsum('bmc,bc->bm', signal, coeff[:, :3])
        fraction = 1 / np.maximum(clean.std(axis=1), 1e-8)
        left, right = np.quantile(fraction, [.12, .88])
        extra = (right-left)*.18 + .013
        lower, upper = max(.115, left-extra), min(.41, right+extra)
        if lower < upper:
            self.fractions = (lower, upper)

    def width_penalty(self, width):
        lo, hi = self.width_range
        distance = np.maximum(np.maximum(lo-width, width-hi), 0)
        return -2*np.log(.035 + .965*np.exp(-.5*(distance/1.35)**2))

    def estimate_width_range(self, curve):
        likelihood = np.exp(-.5*(curve-curve.min(axis=1, keepdims=True)))
        likelihood /= likelihood.sum(axis=1, keepdims=True)
        # Infer the support of a uniform width population, allowing soft edges
        # for uncertainty in the profiled likelihood and the coarse grid.
        candidates = [(lo, hi) for lo in np.arange(10., 23.) for hi in np.arange(lo+5., 31.)]
        values = []
        for interval in candidates:
            self.width_range = interval
            prior = np.exp(-.5*self.width_penalty(self.widths))
            prior[[0, -1]] *= .65
            score = likelihood @ (prior/prior.sum())
            values.append(np.log(score).sum() + .22*(interval[1]-interval[0]))
        self.width_range = candidates[np.argmax(values)]

    def posterior(self, centres, costs):
        # Balance soft centre occupancies with the known bounds. Keep the
        # globally assigned centre in the posterior even when it is locally
        # less likely.
        count = min(9, self.sites)
        shifted = costs - costs.min(axis=1, keepdims=True)
        probability = np.exp(-.5*np.minimum(shifted/1.15, 90))
        factor = np.ones(self.sites)
        if self.sites <= self.events <= 2*self.sites:
            for _ in range(90):
                weighted = probability * factor
                occupancy = (weighted / weighted.sum(axis=1, keepdims=True)).sum(axis=0)
                factor *= np.clip(occupancy, 1, 2) / np.maximum(occupancy, 1e-30)
                factor = np.clip(factor, 1e-12, 1e12)
        probability *= factor
        row = np.arange(self.events)
        probability /= probability.sum(axis=1, keepdims=True)
        probability *= .68
        probability[row, centres] += .32
        alternatives = np.argpartition(probability, -count, axis=1)[:, -count:]
        mass = np.take_along_axis(probability, alternatives, axis=1)
        mass /= mass.sum(axis=1, keepdims=True)

        result = np.zeros((self.events, self.sites, 3))
        base = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
        base = base.reshape(self.sites, len(self.widths), self.channels, 3)
        fine = np.linspace(10., 30., 21)
        locations = np.minimum((fine-10).astype(int)//2, len(self.widths)-3)
        fraction = (fine-self.widths[locations])/2
        interpolation = np.stack(((fraction-1)*(fraction-2)/2, fraction*(2-fraction),
                                  fraction*(fraction-1)/2), axis=-1)
        for column in range(count):
            chosen = alternatives[:, column]
            if mass[:, column].max() < .007:
                continue
            coarse = base[chosen]
            field = sum(coarse[:, locations+k] * interpolation[None, :, k, None, None] for k in range(3))
            design = np.empty((*field.shape[:-1], 5))
            for index, rows in enumerate(self.segments):
                design[rows, ..., :3] = field[rows] * (self.gain[index]/self.profile)[None, None, :, None]
                design[rows, ..., 3:] = self.nuisance(index)
            weight = np.broadcast_to(self.weight[:, None], design.shape[:-1])
            data = np.broadcast_to(self.y[:, None], design.shape[:-1])
            inverse, coeff, residual = _linear_fit(design, weight, data)
            error = np.sum(weight*residual**2, axis=-1)
            norm = np.linalg.norm(coeff[..., :3], axis=-1)*self.scale[:, None]
            unit = coeff[..., :3] / np.maximum(np.linalg.norm(coeff[..., :3], axis=-1, keepdims=True), 1e-12)
            norm_error = self.scale[:, None]*np.sqrt(np.maximum(
                np.einsum('bwi,bwij,bwj->bw', unit, inverse[..., :3, :3], unit), 1e-16))
            error += np.maximum(np.maximum(.60-norm, norm-1.60), 0)**2 / (norm_error**2 + .025**2)
            clean = np.einsum('bwmc,bwc->bwm', field, coeff[..., :3])
            noise_fraction = 1 / np.maximum(clean.std(axis=-1), 1e-8)
            if self.fractions is not None:
                lo, hi = self.fractions
                outside = np.maximum(np.maximum(lo-noise_fraction, noise_fraction-hi), 0)
                error += (outside / .018)**2
            if self.width_range is not None:
                error += self.width_penalty(fine)
            error -= error.min(axis=1, keepdims=True)
            posterior = np.exp(-.5*error/1.15)
            posterior /= posterior.sum(axis=1, keepdims=True)
            moment = unit*np.clip(norm, .6, 1.6)[..., None]
            kernel = np.exp(-self.distance[chosen, None, :] / (2*fine[None, :, None]**2))
            kernel /= np.linalg.norm(kernel, axis=-1, keepdims=True)
            result += mass[:, column, None, None] * (kernel.transpose(0, 2, 1) @ (posterior[..., None]*moment))
        return result

    def reconcile_mixture(self, result, centres):
        direction = result.sum(axis=1)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-15)
        magnitude = np.maximum(np.einsum('bnc,bc->bn', result, direction), 0)
        norm = np.linalg.norm(magnitude, axis=1)
        shape = magnitude / np.maximum(norm[:, None], 1e-15)

        # Reconcile the signed direction with the effective field of the
        # posterior spatial profile, using the recovered clean channels.
        field = self.flat[0] + self.blend*(self.flat[1]-self.flat[0])
        response = (shape @ field).reshape(self.events, self.channels, 3)
        design = np.empty((self.events, self.channels, 5))
        for index, rows in enumerate(self.segments):
            design[rows, :, :3] = response[rows] * (self.gain[index]/self.profile)[None, :, None]
            design[rows, :, 3:] = self.nuisance(index)
        _, coeff, _ = _linear_fit(design, self.weight, self.y)
        fitted = coeff[:, :3]*self.scale[:, None]
        fitted_norm = np.linalg.norm(fitted, axis=1)
        fitted *= (np.minimum(fitted_norm, 1.6) / np.maximum(fitted_norm, 1e-15))[:, None]
        moment = .65*norm[:, None]*direction + .35*fitted
        size = np.linalg.norm(moment, axis=1)
        moment *= (np.clip(size, .12, 1.65) / np.maximum(size, 1e-15))[:, None]
        result = shape[..., None] * moment[:, None]
        missing = (norm < 1e-15) | (size < 1e-15)
        result[missing] = 0
        result[missing, centres[missing], 0] = .60
        return result

    def run(self):
        # Begin with forgiving residual weights while the sensor calibration
        # and the spatial location are still uncertain.
        for iteration in range(15):
            physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
            centres, widths, _, curves = self.search(physical, assignment=iteration >= 8)
            cutoff = max(3.85, 5.5 - .23*iteration)
            fit = self.fit(centres, widths, 3, cutoff)
            self.calibrate(fit)
            if iteration in (3, 6):
                self.update_boundary(fit[2])
            if iteration >= 4:
                self.noise_range(fit[2], fit[6])
            if iteration in (9, 13) and self.events >= self.sites:
                self.estimate_width_range(curves[np.arange(self.events), centres])

        physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
        centres, widths, costs, _ = self.search(physical, assignment=True, marginal=True)
        self.fit(centres, widths, 5, 3.8)
        centres, widths, costs, _ = self.search(physical, assignment=True, marginal=True)
        return self.reconcile_mixture(self.posterior(centres, costs), centres)


def _signal_covariance(field):
    centred = field - field.mean(axis=1, keepdims=True)
    return centred.transpose(0, 2, 1) @ centred / field.shape[1]


def _linear_fit(design, weight, data):
    weighted = design.swapaxes(-1, -2) * weight[..., None, :]
    normal = weighted @ design
    diagonal = np.arange(normal.shape[-1])
    normal[..., diagonal, diagonal] += 1e-8 * (1 + normal[..., diagonal, diagonal])
    inv = np.linalg.inv(normal)
    coeff = (inv @ (weighted @ data[..., None]))[..., 0]
    return inv, coeff, data - (design @ coeff[..., None])[..., 0]


def _project(design, weight, inverse, values):
    return values - design @ (inverse @ ((design.transpose(0, 2, 1) * weight[:, None]) @ values))
