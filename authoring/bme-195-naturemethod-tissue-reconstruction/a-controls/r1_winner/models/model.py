"""Coordinate denoising with sequential molecular and capture likelihoods."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
import torch
from torch import nn

from models.sampling import NoiseModel
from models.self_attention import SelfAttention, squared_distances


def shear_basis(x):
    return np.column_stack((np.ones_like(x), np.sin(6 * x), np.cos(6 * x), np.sin(12 * x)))


def shear_slope(x, coefficients):
    return (
        6 * coefficients[1] * np.cos(6 * x)
        - 6 * coefficients[2] * np.sin(6 * x)
        + 12 * coefficients[3] * np.cos(12 * x)
    )


class Capture:
    def __init__(self, observation, order):
        self.count = observation["count"][np.ix_(order, order)]
        self.bins = float(observation["bins"])
        self.ambient = float(observation["ambient"])
        self.rate = float(observation["rate"])
        self.inverse_radius_sq = 1 / float(observation["radius"]) ** 2
        self.efficiency = observation["efficiency"][order]
        mix = observation["mix"][np.ix_(order, order)]
        self.partner = np.argmax(mix - np.diag(mix.diagonal()), axis=1)
        self.diagonal = mix.diagonal()
        self.spill = 1 - self.diagonal

        design = shear_basis(np.linspace(-0.6, 0.6, 24))
        self.scan_mean = np.linalg.lstsq(design, observation["scan"], rcond=None)[0]
        self.shear_scale = 0.004
        self.scan_precision = (self.shear_scale / 0.016)**2 * (design.T @ design)

    def coefficients(self, adjustment):
        return self.scan_mean + self.shear_scale * adjustment

    def shear_bounds(self, optimizer_scale):
        low = (-0.07 - self.scan_mean.ravel()) / (self.shear_scale * optimizer_scale)
        high = (0.07 - self.scan_mean.ravel()) / (self.shear_scale * optimizer_scale)
        return list(zip(low, high))

    def deform(self, positions, adjustment):
        shear = self.coefficients(adjustment)
        x = positions[:, 0] + shear_basis(positions[:, 1]) @ shear[:, 0]
        y = positions[:, 1] + shear_basis(x) @ shear[:, 1]
        return np.column_stack((x, y))

    def undo(self, positions, adjustment):
        shear = self.coefficients(adjustment)
        x = positions[:, 0]
        vertical = shear_basis(x)
        v = positions[:, 1] - vertical @ shear[:, 1]
        horizontal = shear_basis(v)
        u = x - horizontal @ shear[:, 0]

        def pullback(gradient):
            du = gradient[:, 0]
            dv = gradient[:, 1] - du * shear_slope(v, shear[:, 0])
            dx = du - dv * shear_slope(x, shear[:, 1])
            coefficients_gradient = -np.column_stack((horizontal.T @ du, vertical.T @ dv))
            return np.column_stack((dx, dv)), self.shear_scale * coefficients_gradient

        return np.column_stack((u, v)), pullback

    def mix_pairs(self, values):
        mixed = self.diagonal[:, None] * values + self.spill[:, None] * values[self.partner]
        return mixed * self.diagonal + mixed[:, self.partner] * self.spill

    def signal(self, positions, label, avidity):
        endpoint = self.efficiency * label * np.exp(avidity)
        distance = squared_distances(positions, positions)
        signal = self.rate * (endpoint[:, None] * endpoint) * np.exp(
            -0.5 * self.inverse_radius_sq * distance
        )
        np.fill_diagonal(signal, 0)
        return endpoint, signal

    def loss_entries(self, intensity, count):
        scaled = intensity / self.bins
        return (self.bins - count) * scaled - count * np.log(-np.expm1(-scaled))

    def likelihood(self, positions, label, avidity):
        _, signal = self.signal(positions, label, avidity)
        intensity = self.ambient + self.mix_pairs(signal)
        loss = 0.5 * self.loss_entries(intensity, self.count).sum()
        scaled = intensity / self.bins
        # The diagonal is discarded, including signal spilled into it.
        np.fill_diagonal(scaled, 1)
        sensitivity = 0.5 * (
            self.bins - self.count - self.count / np.expm1(np.minimum(scaled, 700))
        ) / self.bins
        np.fill_diagonal(sensitivity, 0)
        weights = signal * self.mix_pairs(sensitivity)
        total = weights.sum(axis=1)
        gradient = 2 * self.inverse_radius_sq * (weights @ positions - total[:, None] * positions)
        return loss - 0.5 * np.trace(intensity), gradient, 2 * total

    def relocation(self, positions, label, avidity, prior_center, prior_precision):
        """Propose remote matches for rows poorly explained by the local fit."""
        endpoint, signal = self.signal(positions, label, avidity)
        intensity = self.ambient + self.mix_pairs(signal)
        entries = self.loss_entries(intensity, self.count)
        occupied = self.count / self.bins
        saturated = -xlogy(self.count, occupied) - xlogy(self.bins - self.count, 1 - occupied)
        mismatch = entries - saturated
        np.fill_diagonal(mismatch, 0)
        worst = np.argsort(-mismatch.sum(axis=1) / np.sqrt(1 + (intensity > 1).sum(axis=1)))[:10]
        axis = np.linspace(-1.05, 1.05, 37)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        kernel = np.exp(-0.5 * self.inverse_radius_sq * squared_distances(grid, positions))
        proposal = positions.copy()
        for i in worst:
            if self.spill[i]:
                p = self.partner[i]
                rows = np.array([i, p])
                coeff = np.array([self.diagonal[i], self.spill[i]])
            else:
                rows = np.array([i])
                coeff = np.array([1.])
            others = np.ones(len(positions), dtype=bool)
            others[rows] = False
            change = self.rate * endpoint[i] * endpoint * kernel - signal[i]
            change[:, i] = 0
            spilled = change * self.diagonal + change[:, self.partner] * self.spill
            updated = intensity[rows][:, others] + coeff[:, None] * spilled[:, None, others]
            improvement = (entries[rows][:, others] - self.loss_entries(
                np.maximum(updated, self.ambient), self.count[rows][:, others]
            )).sum(axis=(1, 2))
            if len(rows) == 2:
                pair = intensity[i, p] + coeff[0] * spilled[:, p] + coeff[1] * spilled[:, i]
                improvement += entries[i, p] - self.loss_entries(np.maximum(pair, self.ambient),
                                                                  self.count[i, p])
            penalty = 0.5 * prior_precision * (
                np.sum((grid - prior_center[i])**2, axis=1)
                - np.sum((positions[i] - prior_center[i])**2)
            )
            improvement -= penalty
            best = improvement.argmax()
            if improvement[best] > 13 and np.linalg.norm(grid[best] - positions[i]) > 0.08:
                proposal[i] = grid[best]
        return proposal


def illumination(positions, aim, width):
    delta = positions - aim
    bright = 0.85 * np.exp(-0.5 * np.einsum("ij,ij->i", delta, delta) / width**2)
    return 0.15 + bright, (-bright / width**2)[:, None] * delta


class Model(nn.Module):
    def __init__(self, section):
        super().__init__()
        # Use the observed panel to make optimizer reductions independent of row order.
        m = len(section["anchor"])
        panel = section["x"]
        anchor_order = np.lexsort(panel[:m, ::-1].T)
        self.query_order = np.lexsort(panel[m:, ::-1].T)
        self.output_order = np.argsort(self.query_order)
        order = np.r_[anchor_order, m + self.query_order]
        ordered = dict(section, anchor=section["anchor"][anchor_order],
                       mix=section["mix"][np.ix_(order, order)])
        for key in ("x", "kind", "lane", "noise", "read"):
            ordered[key] = section[key][order]
        self.self_attn = SelfAttention(ordered)
        self.origin = section["anchor"].mean(axis=0)
        self.width = float(section["focus"])
        self.sampler = NoiseModel(8)

    def fit(self, start, narrow=None):
        broad = self.broad
        q = len(self.first_aim)
        two = narrow is not None
        # Balance position, endpoint and scan updates in the optimizer.
        scale = np.r_[np.full(4 * q, 0.035), np.full(q, 0.20),
                      np.full(16 if two else 8, 0.60)]
        slip_precision = self.slip ** -2
        avidity_precision = 0.28 ** -2
        k = self.recoil

        def objective(flat):
            params = flat * scale
            first = params[:2 * q].reshape(q, 2)
            b = params[2 * q:4 * q].reshape(q, 2)
            v = params[4 * q:5 * q]
            shear_b = params[5 * q:5 * q + 8].reshape(4, 2)
            before_b, pull_b = broad.undo(b, shear_b)
            scan_b = broad.scan_precision @ shear_b
            scan_loss = np.sum(shear_b * scan_b)
            if two:
                c = first
                shear_c = params[5 * q + 8:].reshape(4, 2)
                before_c, pull_c = narrow.undo(c, shear_c)
                scan_c = narrow.scan_precision @ shear_c
                scan_loss += np.sum(shear_c * scan_c)
                r = (k * before_b + before_c) / (1 + k)
            else:
                r = first

            displacement = before_b - r
            loss, dr = self.self_attn(r)
            excess = r - np.clip(r, -1, 1)
            loss += 0.5e6 * np.sum(excess**2)
            dr += 1e6 * excess
            loss += 0.5 * (
                slip_precision * np.sum(displacement**2)
                + avidity_precision * np.dot(v, v)
                + scan_loss
            )
            du = slip_precision * displacement
            dr -= du

            a, da = illumination(r, self.first_aim, self.width)
            value, db, dv = broad.likelihood(b, a, v)
            loss += value
            dr += (dv / a)[:, None] * da
            if two:
                f, df = illumination(b, self.second_aim, 0.8 * self.width)
                remaining = 1 - 0.45 * a
                value, dc, dv_second = narrow.likelihood(c, remaining * f, v)
                loss += value
                dr -= (0.45 * dv_second / remaining)[:, None] * da
                db += (dv_second / f)[:, None] * df
                dv += dv_second
                dc_coupled, ds_c = pull_c(dr / (1 + k))
                dfirst = dc + dc_coupled
                du += (k / (1 + k)) * dr
            else:
                dfirst = dr

            db_coupled, ds_b = pull_b(du)
            gradient = np.r_[dfirst.ravel(), (db + db_coupled).ravel(),
                             dv + avidity_precision * v, (ds_b + scan_b).ravel()]
            if two:
                gradient = np.r_[gradient, (ds_c + scan_c).ravel()]
            return loss, gradient * scale

        bounds = [(None, None)] * len(scale)
        if not two:
            bounds[:2 * q] = [(-1 / s, 1 / s) for s in scale[:2 * q]]
        bounds[4 * q:5 * q] = [(-8, 8)] * q
        bounds[5 * q:5 * q + 8] = broad.shear_bounds(scale[5 * q])
        if two:
            bounds[5 * q + 8:] = narrow.shear_bounds(scale[5 * q + 8])

        def optimize(initial):
            return minimize(
                objective, initial / scale, jac=True, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 155 if two else 115, "ftol": 2e-11, "gtol": 0.008, "maxcor": 14},
            )

        solution = optimize(start)
        fit = solution.x * scale
        first = fit[:2 * q].reshape(q, 2)
        b = fit[2 * q:4 * q].reshape(q, 2)
        v = fit[4 * q:5 * q]
        shear_b = fit[5 * q:5 * q + 8].reshape(4, 2)
        proposal = fit.copy()
        if two:
            before_b, _ = broad.undo(b, shear_b)
            before_c, _ = narrow.undo(first, fit[-8:].reshape(4, 2))
            r = (k * before_b + before_c) / (1 + k)
            a, _ = illumination(r, self.first_aim, self.width)
            f, _ = illumination(b, self.second_aim, 0.8 * self.width)
            moved = narrow.relocation(first, (1 - 0.45 * a) * f, v, first,
                                      slip_precision / (1 + k)**2)
            proposal[:2 * q] = moved.ravel()
        else:
            a, _ = illumination(first, self.first_aim, self.width)
            center = broad.deform(first, shear_b)
            moved = broad.relocation(b, a, v, center, slip_precision)
            proposal[2 * q:4 * q] = moved.ravel()

        if np.any(proposal != fit):
            candidate = optimize(proposal)
            if candidate.fun < solution.fun:
                fit = candidate.x * scale
        return fit

    def forward(self, frame):
        t = frame.t
        if t == 8:
            self.first_aim = self.self_attn.localize()
            return self.first_aim[self.output_order]

        q = len(self.first_aim)
        if t == 7:
            observation = frame.captures[0]
            self.broad = Capture(observation, self.query_order)
            self.slip = float(observation["slip"])
            self.recoil = float(observation["recoil"])
            b = self.broad.deform(self.first_aim, np.zeros((4, 2)))
            start = np.r_[self.first_aim.ravel(), b.ravel(), np.zeros(q + 8)]
            self.broad_fit = self.fit(start)
            self.second_aim = np.clip(self.broad_fit[2 * q:4 * q].reshape(q, 2), -1, 1)

        if t >= 5:
            return self.second_aim[self.output_order]

        if t == 4:
            narrow = Capture(frame.captures[1], self.query_order)
            b = self.broad_fit[2 * q:4 * q].reshape(q, 2)
            before_b, _ = self.broad.undo(b, self.broad_fit[-8:].reshape(4, 2))
            r = self.broad_fit[:2 * q].reshape(q, 2)
            c = narrow.deform(r - self.recoil * (before_b - r), np.zeros((4, 2)))
            start = np.r_[c.ravel(), self.broad_fit[2 * q:], np.zeros(8)]
            fit = self.fit(start, narrow)
            c = fit[:2 * q].reshape(q, 2)
            b = fit[2 * q:4 * q].reshape(q, 2)
            before_b, _ = self.broad.undo(b, fit[-16:-8].reshape(4, 2))
            before_c, _ = narrow.undo(c, fit[-8:].reshape(4, 2))
            self.reference = np.clip((self.recoil * before_b + before_c) / (1 + self.recoil), -1, 1)
            self.recoil_map = np.clip(c, -1, 1)

        if t >= 2:
            return self.recoil_map[self.output_order]

        # Undo the sampler's residual contribution from the displaced frames.
        step = torch.tensor(1)
        a = (self.sampler.get_alpha_pos_ts(step - 1, step)
             * self.sampler.get_sigma_pos_sq_ratio(step - 1, step)).item()
        b = self.sampler.get_positions_prefactor(step - 1, step).item()
        current = frame.positions[0, -q:].detach().numpy()
        final_offset = self.reference[self.output_order] - self.origin
        clean = self.origin + (final_offset - a * (current - self.origin)) / b
        return np.clip(clean, -1, 1)
