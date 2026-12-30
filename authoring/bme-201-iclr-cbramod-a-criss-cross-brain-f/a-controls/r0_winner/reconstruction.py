"""Rank-one group fitting for a single differential recording."""

import math

import torch


def residualize(q, matrix):
    return matrix - q @ (q.T @ matrix)


def group_coordinates(fields):
    """Return orthonormal line coordinates and maps to and from coefficients."""
    u, s, vh = torch.linalg.svd(fields, full_matrices=False)
    keep = s > s[:, :1] * 1e-11
    reciprocal = torch.where(keep, 1 / s, 0)
    return u * keep[:, None, :], s[:, :, None] * vh, vh.mT * reciprocal[:, None, :]


def unit_rows(matrix):
    norms = torch.linalg.vector_norm(matrix, dim=1, keepdim=True)
    return matrix / norms.clamp_min(1e-100)


def spectral_metric(y, rank, mode):
    u, s, _ = torch.linalg.svd(y, full_matrices=False)
    u, s = u[:, :rank], s[:rank]
    if mode == "energy":
        return u * s
    if mode == "weighted":
        return u * (s / torch.sqrt(s.square() + y.shape[1]))
    return u


def matched_groups(fields, metric, *, covariance=False):
    if covariance:
        gram = fields.mT @ (metric @ fields)
    else:
        projected = fields.mT @ metric
        gram = projected @ projected.mT
    scores, vectors = torch.linalg.eigh(gram)
    return scores[:, -1], vectors[:, :, -1]


def clean_rows(row_count, bad):
    good = torch.ones(row_count, dtype=torch.bool)
    good[bad] = False
    return good


class Fit:
    def __init__(self, geometry, support, dirs):
        self.geometry = geometry
        self.support = support
        self.dirs = dirs
        fields = geometry.fields[support]
        self.design = (fields @ dirs.unsqueeze(-1)).squeeze(-1).T.contiguous()
        inverse = torch.linalg.pinv(self.design, rtol=1e-11)
        self.inverse = inverse
        self.drives = inverse @ geometry.y
        self.residual = geometry.y - self.design @ self.drives
        self.loss = self.residual.square().sum().item()

    def refine(self, iterations=35):
        fit = self
        fields = fit.geometry.fields[fit.support]
        damping = 1e-6
        for _ in range(iterations):
            dirs = fit.dirs
            axes = torch.eye(3, dtype=dirs.dtype)[dirs.abs().argmin(dim=1)]
            first = unit_rows(torch.linalg.cross(dirs, axes))
            tangent = torch.stack((first, torch.linalg.cross(dirs, first)), dim=-1)
            variation = (fields @ tangent).transpose(0, 1).reshape(fit.design.shape[0], -1)
            projected = variation - fit.design @ (fit.inverse @ variation)
            weights = fit.drives.repeat_interleave(2, dim=0)
            inverse = fit.inverse.T.repeat_interleave(2, dim=1)
            residual_products = variation.T @ fit.residual

            # The variable-projection Jacobian has two orthogonal terms.
            gram = (projected.T @ projected) * (weights @ weights.T)
            gram += (inverse.T @ inverse) * (residual_products @ residual_products.T)
            rhs = ((projected.T @ fit.residual) * weights).sum(dim=1)
            scale = gram.diag().clamp_min(1e-24).sqrt()
            rhs = rhs / scale
            if rhs.abs().max() < 1e-8:
                break
            gram = gram / scale[:, None] / scale
            identity = torch.eye(len(rhs), dtype=rhs.dtype)
            for _ in range(9):
                step = torch.linalg.solve(gram + damping * identity, rhs) / scale
                updated = unit_rows(dirs + (tangent @ step.reshape(-1, 2, 1)).squeeze(-1))
                trial = Fit(fit.geometry, fit.support, updated)
                if trial.loss < fit.loss:
                    improvement = fit.loss - trial.loss
                    fit = trial
                    damping = max(damping * 0.25, 1e-9)
                    break
                damping *= 10
            else:
                break
            if improvement < 1e-10 * max(fit.loss, 1.0):
                break
        return fit

    def swap_groups(self, attempts, relaxed=False):
        geometry = self.geometry
        proposals = []
        for index in range(len(self.support)):
            keep = torch.arange(len(self.support)) != index
            design = self.design[:, keep]
            if relaxed:
                design = geometry.fields[self.support[keep]].transpose(0, 1).flatten(1)
                if design.shape[1] + 3 >= len(design) - geometry.b.shape[1]:
                    continue
            q = torch.linalg.qr(design, mode="reduced")[0]
            y = residualize(q, geometry.y)
            candidates, _, to_direction = group_coordinates(residualize(q, geometry.fields))
            scores, vectors = matched_groups(candidates, geometry.covariance, covariance=True)
            scores[self.support[keep]] = -torch.inf
            scores[self.support[index]] = -torch.inf
            y_energy = y.square().sum().item()
            for group in torch.argsort(scores, descending=True, stable=True)[:2].tolist():
                proposals.append((y_energy - scores[group].item(), index, group,
                                  to_direction[group] @ vectors[group]))

        best = self
        proposals.sort(key=lambda proposal: proposal[0])
        selected = proposals[:attempts]
        if relaxed:
            # Each leave-one-group-out fit has a different residual. Retain
            # candidates from each slot when testing the relaxed proposals.
            best_by_slot = {}
            for proposal in proposals:
                best_by_slot.setdefault(proposal[1], proposal)
            selected = best_by_slot.values()
        for _, index, group, direction in selected:
            support = self.support.clone()
            support[index] = group
            dirs = self.dirs.clone()
            dirs[index] = unit_rows(direction[None])[0]
            trial = Fit(geometry, support, dirs).refine()
            if trial.loss < best.loss - 1e-8:
                best = trial
        return best

    def raw_directions(self):
        return (self.geometry.to_raw[self.support] @ self.dirs.unsqueeze(-1)).squeeze(-1)


class Geometry:
    def __init__(self, problem, bad):
        self.bad = bad.sort().values
        self.good = clean_rows(len(problem.y), bad)
        self.b = problem.b[self.good]
        self.q = torch.linalg.qr(self.b, mode="reduced")[0]
        self.y = residualize(self.q, problem.y[self.good])
        self.covariance = self.y @ self.y.T
        fields = residualize(self.q, problem.a[:, self.good, :])
        self.fields, self.from_raw, self.to_raw = group_coordinates(fields)

    def initialize(self, count, mode):
        if mode == "subspace":
            metric = spectral_metric(self.y, count, "hard")
            scores, dirs = matched_groups(self.fields, metric)
            support = torch.argsort(scores, descending=True, stable=True)[:count]
            return Fit(self, support, dirs[support]).refine()

        support, dirs, columns = [], [], []
        q = self.y[:, :0]
        available = torch.arange(len(self.fields))
        for index in range(count):
            fields, _, to_direction = group_coordinates(residualize(q, self.fields[available]))
            y = residualize(q, self.y)
            if mode in ("energy", "relaxed"):
                scores, vectors = matched_groups(fields, self.covariance, covariance=True)
            else:
                metric = spectral_metric(y, count - index, "weighted")
                scores, vectors = matched_groups(fields, metric)
            position = int(scores.argmax())
            group = int(available[position])
            direction = to_direction[position] @ vectors[position]
            direction = unit_rows(direction[None])[0]
            support.append(group)
            dirs.append(direction)
            if mode == "relaxed" and 3 * (index + 1) + 3 < len(y) - self.b.shape[1]:
                q = torch.linalg.qr(self.fields[support].transpose(0, 1).flatten(1), mode="reduced")[0]
            else:
                columns.append(self.fields[group] @ direction)
                if len(columns) != len(support):
                    columns = [self.fields[site] @ vector for site, vector in zip(support, dirs)]
                q = torch.linalg.qr(torch.stack(columns, dim=1), mode="reduced")[0]
            available = available[available != group]
        if mode == "relaxed":
            design = self.fields[support].transpose(0, 1).flatten(1)
            coefficients = (torch.linalg.pinv(design, rtol=1e-11) @ self.y).reshape(count, 3, -1)
            dirs = torch.linalg.svd(coefficients, full_matrices=False)[0][:, :, 0]
            return Fit(self, torch.tensor(support), dirs).refine()
        return Fit(self, torch.tensor(support), torch.stack(dirs)).refine()


class Problem:
    def __init__(self, response, data, active, faults, groups):
        self.a = response[:, :3 * groups].reshape(len(data), groups, 3).transpose(0, 1)
        self.b = response[:, 3 * groups:]
        self.y = data
        self.active = active
        self.faults = faults
        dof = len(data) - faults - active - self.b.shape[1]
        self.noise_loss = max(1, dof * data.shape[1] - 2 * active)

        q = torch.linalg.qr(self.b, mode="reduced")[0]
        self.projected_data = residualize(q, data)
        self.projected_axes = residualize(q, torch.eye(len(data), dtype=data.dtype))
        self.projected_fields = residualize(q, self.a)

    def guess_faults(self, mode):
        metric = spectral_metric(self.projected_data, self.active + self.faults, mode)
        axes = unit_rows(self.projected_axes.T)
        scores = (axes @ metric).square().sum(dim=1)
        return torch.argsort(scores, descending=True, stable=True)[:self.faults]

    def joint_guess(self):
        """Pursue event and fault columns together in the nuisance complement."""
        fields = self.projected_fields
        available = torch.arange(len(fields))
        axes = torch.arange(len(self.y))
        support, bad, columns, directions = [], [], [], []
        q = self.y[:, :0]
        for _ in range(self.active + self.faults):
            y = residualize(q, self.projected_data)
            if len(support) < self.active:
                projected, _, to_raw = group_coordinates(residualize(q, fields[available]))
                scores, vectors = matched_groups(projected, y)
                group = int(scores.argmax())
                event_score = scores[group].item()
            else:
                event_score = -1.0
            if len(bad) < self.faults:
                lines = unit_rows(residualize(q, self.projected_axes[:, axes]).T)
                scores = (lines @ y).square().sum(dim=1)
                axis = int(scores.argmax())
                fault_score = scores[axis].item()
            else:
                fault_score = -1.0
            if event_score >= fault_score:
                candidate = int(available[group])
                direction = to_raw[group] @ vectors[group]
                support.append(candidate)
                directions.append(direction)
                columns.append(fields[candidate] @ direction)
                available = available[available != candidate]
            else:
                candidate = int(axes[axis])
                bad.append(candidate)
                columns.append(self.projected_axes[:, candidate])
                axes = axes[axes != candidate]
            q = torch.linalg.qr(torch.stack(columns, dim=1), mode="reduced")[0]

        geometry = Geometry(self, torch.tensor(bad))
        support = torch.tensor(support)
        dirs = (geometry.from_raw[support] @ torch.stack(directions).unsqueeze(-1)).squeeze(-1)
        return Fit(geometry, support, unit_rows(dirs)).refine()

    def design(self, fit):
        neural = (self.a[fit.support] @ fit.raw_directions().unsqueeze(-1)).squeeze(-1).T
        return torch.cat((neural, self.b), dim=1)

    def swap_faults(self, fit):
        good, bad = fit.geometry.good, fit.geometry.bad
        design = self.design(fit)
        healthy, faulty = design[good], design[bad]
        inverse = torch.linalg.pinv(healthy, rtol=1e-11)
        cross = (healthy @ inverse) @ (faulty @ inverse).T
        denominator = 1 + (faulty @ inverse).square().sum(dim=1)
        leverage = (healthy * inverse.T).sum(dim=1)
        residual = self.y - design @ (inverse @ self.y[good])
        residual_good, residual_bad = residual[good], residual[bad]
        # Compute the effect of restoring each faulty row, then use the
        # updated residual and leverage to score dropping each healthy row.
        factor = cross / denominator
        energy_bad = residual_bad.square().sum(dim=1)
        energy_new_good = residual_good.square().sum(dim=1)[:, None]
        energy_new_good = (energy_new_good - 2 * factor * (residual_good @ residual_bad.T)
                           + factor.square() * energy_bad)
        reduction = (energy_new_good / (1 - leverage[:, None] + factor * cross).clamp_min(1e-10)
                     - energy_bad / denominator)
        best = fit
        ranking = torch.argsort(reduction.flatten(), descending=True, stable=True)
        for entry in ranking[:3].tolist():
            add, restore = divmod(entry, len(bad))
            if reduction[add, restore] <= 1e-8:
                break
            new_bad = bad.clone()
            new_bad[restore] = torch.where(good)[0][add]
            geometry = Geometry(self, new_bad)
            dirs = (geometry.from_raw[fit.support] @ fit.raw_directions().unsqueeze(-1)).squeeze(-1)
            trial = Fit(geometry, fit.support, unit_rows(dirs)).refine()
            if trial.loss < best.loss - 1e-8:
                best = trial
        return best

    def polish(self, fit, rounds):
        for _ in range(rounds):
            before = fit
            fit = self.swap_faults(fit)
            close = fit.loss < self.noise_loss + 4 * math.sqrt(2 * self.noise_loss)
            fit = fit.swap_groups(2 if close else 5)
            if fit is before and not close:
                fit = fit.swap_groups(0, relaxed=True)
            if fit is before:
                break
        return fit

    def estimate(self):
        # The spectral starts look for dictionary directions inside the
        # measured signal space. The pursuit starts also use signal power
        # and can work when some of the active drives are highly correlated.
        best = None
        geometries = {}
        for fault_mode, event_mode in (
            ("hard", "subspace"), ("hard", "weighted"), ("weighted", "weighted"),
            ("hard", "relaxed"), ("energy", "energy"), (None, None), ("weighted", "subspace"),
            ("hard", "energy"), ("energy", "weighted")
        ):
            if fault_mode is None:
                fit = self.joint_guess()
            else:
                bad = self.guess_faults(fault_mode)
                key = tuple(bad.sort().values.tolist())
                if key not in geometries:
                    geometries[key] = Geometry(self, bad), set()
                geometry, tried = geometries[key]
                if event_mode in tried:
                    continue
                tried.add(event_mode)
                fit = geometry.initialize(self.active, event_mode)
            fit = self.polish(fit, min(10, 2 + self.active + self.faults))
            if best is None or fit.loss < best.loss:
                best = fit
            if best.loss < self.noise_loss + 1.75 * math.sqrt(2 * self.noise_loss):
                if len(geometries) == 1 and event_mode == "subspace":
                    continue
                break
        return best.refine(iterations=60)


def solve(response, data, sigma, active, faults, groups, missing_fields):
    sigma = float(sigma)
    problem = Problem(response, data / sigma, active, faults, groups)
    fit = problem.estimate()
    directions = unit_rows(fit.raw_directions())
    directions[directions.abs().amax(dim=1) == 0, 0] = 1
    design = torch.cat(((problem.a[fit.support] @ directions.unsqueeze(-1)).squeeze(-1).T,
                        problem.b), dim=1)
    healthy = design[fit.geometry.good]
    coefficients = torch.linalg.pinv(healthy, rtol=1e-11) @ data[fit.geometry.good]
    coefficients = bounded_coefficients(coefficients, directions, fit.support, missing_fields, healthy)
    drives = coefficients[:active]
    # Preserve the requested support even if an arbitrary input has a zero drive.
    drives[drives.abs().amax(dim=1) == 0, 0] = 1e-100
    neural = data.new_zeros((groups, 3, data.shape[1]))
    neural[fit.support] = directions.unsqueeze(-1) * drives[:, None, :]
    return neural.flatten(0, 1), coefficients[active:]


def bounded_coefficients(coefficients, directions, support, missing_fields, design):
    count = len(support)
    neural_limits = (25 - 1e-8) / directions.abs().amax(dim=1)
    nuisance_limits = coefficients.new_full((len(coefficients) - count,), 40 - 1e-8)
    limits = torch.cat((neural_limits, nuisance_limits))
    constraints = torch.diag(1 / limits)
    if missing_fields is not None and missing_fields.shape[1]:
        indices = 3 * support[:, None] + torch.arange(3)
        fields = missing_fields[indices].flatten(2).double()
        voltage_fields = (fields * directions.unsqueeze(-1)).sum(dim=1).T
        voltage_constraints = coefficients.new_zeros((len(voltage_fields), len(limits)))
        voltage_constraints[:, :count] = voltage_fields / (100 - 1e-5)
        constraints = torch.cat((constraints, voltage_constraints))

    peak = (constraints @ coefficients).abs().amax(dim=0)
    violating = torch.where(peak > 1)[0].tolist()
    if violating:
        # Whiten the coefficient space by the healthy line design so that
        # Euclidean projection minimizes the change in prediction error.
        _, singular, vh = torch.linalg.svd(design, full_matrices=False)
        singular = singular.clamp_min(singular[0] * 1e-11 + 1e-100)
        to_coefficients = vh.T / singular
        transformed = constraints @ to_coefficients
        origins = singular[:, None] * (vh @ coefficients[:, violating])
        for column, origin in zip(violating, origins.T):
            point = project_bounds(origin, transformed, peak[column])
            candidate = to_coefficients @ point
            repair = (constraints @ candidate).abs().max().clamp_min(1)
            coefficients[:, column] = candidate / repair
    return coefficients


def project_bounds(origin, constraints, peak):
    """Project onto symmetric linear bounds with a feasible working set."""
    point = origin * ((1 - 1e-10) / peak)
    rows, signs = [], []
    for _ in range(max(40, 4 * len(origin))):
        if rows:
            equalities = constraints[rows] * origin.new_tensor(signs)[:, None]
            inverse = torch.linalg.pinv(equalities, rtol=1e-11)
            correction = inverse @ (equalities @ origin - 1)
            target = origin - correction
        else:
            target = origin
        change = constraints @ (target - point)
        distances = (1 - change.sign() * (constraints @ point)) / change.abs().clamp_min(1e-100)
        distances[rows] = torch.inf
        fraction, blocker = distances.min(dim=0)
        if fraction < 1 - 1e-10:
            point = point + fraction.clamp_min(0) * (target - point)
            rows.append(int(blocker))
            signs.append(float(change[blocker].sign()))
            continue
        point = target
        if rows:
            multipliers = inverse.T @ correction
            if multipliers.min() < -1e-10:
                release = int(multipliers.argmin())
                rows.pop(release)
                signs.pop(release)
                continue
        break
    return point
