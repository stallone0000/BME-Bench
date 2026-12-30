"""Calibrate a pair of reusable frames against transmission and pulse replay."""

from math import comb

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def _weights(ns):
    counts = np.indices(tuple(n + 1 for n in ns)).reshape(2, -1).T[1:-1]
    fractions = counts / ns
    shared = [(0, 0), (0.5, 0), (0, 0.5)]
    young = shared + [(0.9, 0.25), (0.25, 0.9)]
    old = shared + [(1, 0), (0, 1)]

    def weights(centers):
        delta = fractions - np.array(centers)[:, None, :]
        return np.sqrt(0.01 + np.exp(-24 * np.sum(delta ** 2, axis=-1)))

    return weights(young), weights(old)


def _pulses(ns):
    shape = tuple(n + 1 for n in ns)
    pulses = []
    for donor, probability in [(0, .18), (1, .32), (0, .08), (1, .24), (0, .40)]:
        recipient = 1 - donor
        size = ns[recipient]
        pulse = np.zeros((np.prod(shape), np.prod(shape)))
        for count in np.ndindex(shape):
            fraction = count[donor] / ns[donor]
            gained = probability * fraction
            kept = 1 - probability + gained
            k = count[recipient]
            first = [comb(k, i) * kept**i * (1-kept)**(k-i) for i in range(k+1)]
            second = [comb(size-k, i) * gained**i * (1-gained)**(size-k-i)
                      for i in range(size-k+1)]
            outputs = [list(count) for _ in range(size+1)]
            for i, output in enumerate(outputs):
                output[recipient] = i
            rows = np.ravel_multi_index(np.array(outputs).T, shape)
            pulse[rows, np.ravel_multi_index(count, shape)] = np.convolve(first, second)
        pulses.append(np.ascontiguousarray(pulse[1:-1, 1:-1]))
    return pulses


def _advance(operator, state):
    result = operator @ state[0]
    result[1:] += operator[0] @ state[1:]
    return result


def _trajectory(operator, branch, pulses):
    state = np.concatenate((operator, branch[:, :, None]), axis=2)
    states, inputs = [state], []
    for pulse in pulses:
        previous = pulse @ state
        inputs.append(previous)
        state = _advance(operator, previous)
        state[:, :, -1] += branch
        states.append(state)
    return np.array(states), inputs


class _Replay:
    def __init__(self, transfer, branch, young, old, ns):
        self.branch = branch
        self.pulses = _pulses(ns)
        self.target, _ = _trajectory(transfer, branch, self.pulses)
        inherited = self.target[..., :-1]
        mutation = self.target[..., -1]
        background = mutation[:, :1]
        self.contrast = background * mutation[:, 1:] / (
            background**2 + (.1 * background.mean(axis=-1, keepdims=True))**2
        )
        weights = young[:, :, None] * old[:, None, :]
        horizon = np.sqrt(np.arange(1, 7))[:, None, None, None]
        d = transfer.shape[1]
        contrast = inherited[:, 1:] - self.contrast[..., None] * inherited[:, :1]
        self.inherited = d * horizon * weights / np.linalg.norm(
            weights * inherited, axis=(-2, -1), keepdims=True
        )
        self.adjusted = d * horizon * weights[1:] / np.linalg.norm(
            weights[1:] * contrast, axis=(-2, -1), keepdims=True
        )
        self.mutation = 2 * np.sqrt(d) * young / np.linalg.norm(
            young * mutation, axis=-1, keepdims=True
        )

    def _errors(self, operator):
        states, inputs = _trajectory(operator, self.branch, self.pulses)
        error = states - self.target
        inherited = error[..., :-1]
        adjusted = inherited[:, 1:] - self.contrast[..., None] * inherited[:, :1]
        first = self.inherited * inherited
        second = self.adjusted * adjusted
        third = self.mutation * error[..., -1]
        return (first, second, third), inputs

    def peak(self, operator):
        terms, _ = self._errors(operator)
        return max(np.max(np.abs(term)) for term in terms)

    def loss(self, operator, power):
        terms, inputs = self._errors(operator)
        scale = max(np.max(np.abs(term)) for term in terms)
        if scale == 0:
            return 0., np.zeros_like(operator)
        derivatives = []
        total = 0.
        cutoff = 1e-24 ** (1 / (power - 2))
        for term in terms:
            normalized = term / scale
            # Terms past this cutoff have negligible contributions to the
            # power sum and gradient. Skip powers on those entries.
            active = np.abs(normalized) >= cutoff
            derivative = np.zeros_like(normalized)
            values = normalized[active]
            derivative[active] = np.abs(values) ** (power - 2) * values
            total += np.sum(normalized * derivative)
            derivatives.append(derivative)

        g_first, g_second, g_third = derivatives
        adjoint = np.empty_like(self.target)
        adjoint[..., :-1] = self.inherited * g_first
        g_adjusted = self.adjusted * g_second
        adjoint[:, 1:, :, :-1] += g_adjusted
        adjoint[:, 0, :, :-1] -= np.sum(self.contrast[..., None] * g_adjusted, axis=1)
        adjoint[..., -1] = self.mutation * g_third

        gradient = np.zeros_like(operator)
        for n in range(4, -1, -1):
            g = adjoint[n + 1]
            previous = inputs[n]
            gradient += g @ previous[0].T
            gradient[0] += (g[1:] @ previous[1:].transpose(0, 2, 1)).sum(axis=0)
            back = operator[0].T @ g
            back[0] += (operator[1:].transpose(0, 2, 1) @ g[1:]).sum(axis=0)
            adjoint[n] += self.pulses[n].T @ back
        gradient += adjoint[0, ..., :-1]
        return scale * total**(1/power), gradient * total**(1/power - 1)


def _projector(frame, weight):
    weighted = weight[:, None] * frame
    inverse = cho_solve(cho_factor(weighted.T @ weighted), weighted.T)
    return weighted @ inverse, inverse


def _projector_gradient(projector, inverse, gradient):
    change = (gradient + gradient.T) @ inverse.T
    return change - projector @ change


class _Frames:
    def __init__(self, transfer, young, old, rank, left_constraints=(0,)):
        self.transfer = transfer
        self.young, self.old = young, old
        self.weight = young[:, :, None] * old[:, None, :]
        self.target = self.weight * transfer
        self.d = transfer.shape[1]
        self.fixed_left = qr((1 / young[list(left_constraints)]**2).T, mode="economic")[0]
        self.right_channels = [c for c in range(1, 5) if c not in left_constraints]
        self.left_free = rank - self.fixed_left.shape[1]
        self.right_free = rank - 1 - len(self.right_channels)
        self.mass = transfer[0].sum(axis=0)
        self.mass /= np.linalg.norm(self.mass)
        self.conditions = None

    def _right(self, left_projectors):
        # The value channel needs both mass directions. For the tangents,
        # only the column sum left over after the young projection is needed.
        required = [self.mass]
        for c in self.right_channels:
            residual = (1 - self.young[c] * (left_projectors[c] @ (1 / self.young[c])))
            required.append(self.transfer[c].T @ residual)
        return np.column_stack(required)

    def initial(self):
        target = self.target[0]
        fixed, _ = _projector(self.fixed_left, self.young[0])
        left, _, _ = np.linalg.svd(target - fixed @ target, full_matrices=False)
        left = np.column_stack((self.fixed_left, left[:, :self.left_free] / self.young[0, :, None]))
        left = qr(left, mode="economic")[0][:, :self.left_free + self.fixed_left.shape[1]]
        projectors = [_projector(left, w)[0] for w in self.young]
        required = self._right(projectors)
        basis, triangular = qr(required, mode="economic")
        self.conditions = np.linalg.solve(triangular, np.eye(triangular.shape[0]))
        fixed, _ = _projector(basis, self.old[0])
        projected = projectors[0] @ target
        _, _, right = np.linalg.svd(projected - projected @ fixed, full_matrices=False)
        right = np.column_stack((basis, right[:self.right_free].T / self.old[0, :, None]))
        right = qr(right, mode="economic")[0][:, :self.right_free + basis.shape[1]]
        return np.r_[left[:, self.fixed_left.shape[1]:].ravel(), right[:, basis.shape[1]:].ravel()]

    def decode(self, flat):
        left = np.column_stack((self.fixed_left, flat[:self.d*self.left_free].reshape(self.d, -1)))
        left_info = [_projector(left, w) for w in self.young]
        required = self._right([p for p, _ in left_info])
        right = np.column_stack((required @ self.conditions, flat[self.d*self.left_free:].reshape(self.d, -1)))
        right_info = [_projector(right, w) for w in self.old]
        return left, right, left_info, right_info

    def rebase(self, flat):
        """Reset the coordinates around the current pair of subspaces."""
        left, right, left_info, _ = self.decode(flat)
        left = qr(left, mode="economic")[0]
        required = self._right([p for p, _ in left_info])
        basis, triangular = qr(required, mode="economic")
        self.conditions = np.linalg.solve(triangular, np.eye(triangular.shape[0]))
        right = qr(np.column_stack((basis, right[:, basis.shape[1]:])), mode="economic")[0]
        return np.r_[left[:, self.fixed_left.shape[1]:].ravel(), right[:, basis.shape[1]:].ravel()]

    def objective(self, flat, replay, power):
        try:
            _, _, left_info, right_info = self.decode(flat)
        except np.linalg.LinAlgError:
            return 1e6, np.zeros_like(flat)
        approx = np.empty_like(self.target)
        left_product, right_product = [], []
        for c, ((p, _), (q, _), target) in enumerate(zip(left_info, right_info, self.target)):
            pt, tq = p @ target, target @ q
            if c == 0:
                approx[c] = pt @ q
                left_product.append(tq)
                right_product.append(pt)
            else:
                # The unrepresented tangent is (I - P) T (I - Q)
                # in panel-weighted coordinates.
                left_product.append(target - tq)
                right_product.append(target - pt)
                approx[c] = pt + (target - pt) @ q

        loss, gradient = replay.loss(approx / self.weight, power)
        gradient /= self.weight
        right_grad = np.zeros((self.d, len(self.right_channels) + 1 + self.right_free))
        for c, (q, inverse) in enumerate(right_info):
            g = right_product[c].T @ gradient[c]
            right_grad += self.old[c, :, None] * _projector_gradient(q, inverse, g)

        left_grad = np.zeros((self.d, self.fixed_left.shape[1] + self.left_free))
        required_grad = right_grad[:, :self.conditions.shape[0]] @ self.conditions.T
        for c, (p, inverse) in enumerate(left_info):
            g = gradient[c] @ left_product[c].T
            if c in self.right_channels:
                index = 1 + self.right_channels.index(c)
                vector = self.young[c] * (self.transfer[c] @ required_grad[:, index])
                g -= np.outer(vector, 1 / self.young[c])
            left_grad += self.young[c, :, None] * _projector_gradient(p, inverse, g)

        return loss, np.r_[left_grad[:, self.fixed_left.shape[1]:].ravel(),
                           right_grad[:, self.conditions.shape[0]:].ravel()]

    def calibrated(self, flat):
        left, right, _, _ = self.decode(flat)
        u = qr(left, mode="economic")[0]
        v = qr(right, mode="economic")[0]
        core, left_tail, right_tail = [], [], []
        for c, target in enumerate(self.target):
            du = self.young[c, :, None] * u
            ev = self.old[c, :, None] * v
            ui = cho_solve(cho_factor(du.T @ du), du.T)
            vi = cho_solve(cho_factor(ev.T @ ev), ev.T)
            row = ui @ target
            col = target @ vi.T
            middle = row @ vi.T
            core.append(middle)
            if c:
                left_tail.append((col - du @ middle) / self.young[c, :, None])
                right_tail.append((row.T - ev @ middle.T) / self.old[c, :, None])
        return u, v, np.array(core), np.array(left_tail), np.array(right_tail)


def _decoded(cache):
    u, v, core, left_tail, right_tail = cache
    result = u @ core @ v.T
    result[1:] += left_tail @ v.T + u @ right_tail.transpose(0, 2, 1)
    return result


def _floor_core(u, core):
    """Raise tiny singular values while leaving the column sums intact."""
    threshold = 1.001e-8
    left, singular, right = np.linalg.svd(core)
    if singular[-1] >= threshold:
        return core

    # The left polar factor is positive semidefinite. Keep its mass row
    # fixed and enforce the eigenvalue floor through the Schur complement.
    mass = u.sum(axis=0)
    basis = qr(mass[:, None], mode="full")[0]
    polar = (left * singular) @ left.T
    block = basis.T @ polar @ basis
    coupling = block[1:, 0]
    schur = block[1:, 1:] - np.outer(coupling, coupling) / (block[0, 0] - threshold)
    values, vectors = np.linalg.eigh(schur)
    directions = basis[:, 1:] @ vectors
    correction = (directions * np.maximum(threshold - values, 0)) @ directions.T
    return core + correction @ (left @ right)


def _optimize(frames, flat, replay, power, iterations):
    return minimize(
        frames.objective, flat, args=(replay, power), jac=True, method="L-BFGS-B",
        options={"maxiter": iterations, "maxcor": 24, "ftol": 1e-13, "gtol": 5e-10},
    ).x


def pack(transfer, branch, ns, rank):
    """Fit conserved frames and return their weighted least-squares coefficients."""
    with threadpool_limits(limits=1):
        young, old = _weights(ns)
        replay = _Replay(transfer, branch, young, old, ns)
        best_peak = np.inf
        alternate_constraints = ((0,), (0, 1, 2), (0, 2, 4))
        # Bound the work on larger grids, where each objective evaluation
        # propagates full square matrices at all six horizons.
        budget_scale = min(1., (58 / transfer.shape[1]) ** 3)
        if budget_scale < 1:
            alternate_constraints = alternate_constraints[:2]
        for constraints in alternate_constraints:
            frames = _Frames(transfer, young, old, rank, constraints)
            flat = frames.initial()
            for power, iterations in ((8, 190), (16, 230), (32, 270), (64, 310), (96, 340)):
                candidate = frames.calibrated(flat)
                peak = replay.peak(_decoded(candidate))
                if peak < best_peak:
                    best_peak, best = peak, candidate
                    best_fit = frames, flat
                if best_peak < .30:
                    break
                flat = _optimize(frames, flat, replay, power, max(24, int(iterations * budget_scale)))
            candidate = frames.calibrated(flat)
            peak = replay.peak(_decoded(candidate))
            if peak < best_peak:
                best_peak, best = peak, candidate
                best_fit = frames, flat
            if best_peak < .39:
                break

        if .39 <= best_peak < 1 and budget_scale == 1:
            frames, flat = best_fit
            flat = frames.rebase(flat)
            for power, iterations in ((28, 320), (64, 420), (112, 360)):
                flat = _optimize(frames, flat, replay, power, iterations)
                candidate = frames.calibrated(flat)
                peak = replay.peak(_decoded(candidate))
                if peak < best_peak:
                    best_peak, best = peak, candidate
                if best_peak < .39:
                    break

        u, v, core, left_tail, right_tail = best
        core[0] = _floor_core(u, core[0])
        return u, v, core, left_tail, right_tail
