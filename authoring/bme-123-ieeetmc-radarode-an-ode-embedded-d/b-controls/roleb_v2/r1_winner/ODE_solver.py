import math
import torch
from torch import nn
from .equations import d_x_d_t, d_y_d_t, d_z_d_t
from .ode_params import ODEParams

default_input = torch.Tensor((
        ([5, 0.25, -15.0 * math.pi / 180.0,
          -100.0, 0.1, 25.0 * math.pi / 180.0,
          480.0, 0.1, 40.0 * math.pi / 180.0,
          -120, 0.1, 60.0 * math.pi / 180.0,
          8, 0.4, 135.0 * math.pi / 180.0]))).reshape((1, 15))

def ode1_solver(input_params, ecg_len=200):
    """
    ecg_len: length of ecg signal, determined by estimated period
    input_params: parameters for PQRST, with size (batch_size, 15)
    return
    ecg_signal: with size batch_size * ecg_len
    """
    device = input_params.device
    ode_params = ODEParams(input_params.device, ecg_len)
    batchsize = input_params.shape[0]
    # initial values (do not change)
    x = torch.tensor(
        [-0.417750770388669 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    y = torch.tensor(
        [-0.9085616622823985 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    z = torch.tensor(
        [-0.004551233843726818 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    t = torch.tensor([0.0 for _ in range(input_params.shape[0])]
                     ).reshape((-1, 1)).view(batchsize, 1).to(device)

    x_signal = [x]
    y_signal = [y]
    z_signal = [z]
    for i in range(ecg_len-1):
        x, y, z, t = x.to(device), y.to(device), z.to(device), t.to(device)
        f_x = d_x_d_t(y, x, t, ode_params.omega)
        f_y = d_y_d_t(y, x, t, ode_params.omega)
        f_z = d_z_d_t(x, y, z, t, input_params, ode_params)
        t += 1 / 200

        x_signal.append(x + ode_params.h * f_x)
        y_signal.append(y + ode_params.h * f_y)
        z_signal.append(z + ode_params.h * f_z)

        x = x + ode_params.h * f_x
        y = y + ode_params.h * f_y
        z = z + ode_params.h * f_z

    z_signal = torch.stack(z_signal)
    return z_signal.squeeze(2).permute(1, 0)

def scale_output(input_params):
    # use input_params as the percentage range to scale the default_input
    # default_input = torch.Tensor(default_input)
    input_params = (1+1*input_params) * default_input.to(input_params.device)

    return input_params


class ECGParameterEstimator(nn.Module):
    def __init__(self):
        super(ECGParameterEstimator, self).__init__()

    def forward(self, x):
        # EDIT BELOW
        model, detected, count = x
        if len(detected) < 2 * count:
            anchors = np.linspace(105, max(105, model.size-140), count)
            anchors = np.clip(anchors, 0, model.size-1)
            return np.column_stack((anchors, np.zeros((count, 2))))

        loads = getattr(self, "_loads", (0., 0.))
        fit = _MechanicalFit(model, detected, count, loads)
        parameters = fit.solve(fit.initial, iterations=12)
        packets = fit.packets(parameters)
        if model.repair(packets):
            parameters = fit.solve(parameters, iterations=12)
        parameters = fit.refine_calibration(parameters)
        if model.repair(fit.packets(parameters)):
            parameters = fit.solve(parameters, iterations=7)
        beats = parameters[:5*count].reshape(count, 5)[:, :3].copy()
        beats[:, 1:] = np.clip(beats[:, 1:], -1, 1)
        last_limit = model.size-125
        # Leave room for rounding when epoch offsets are added to the anchors.
        minimum_gap = 90.00001
        if last_limit >= minimum_gap*count:
            beats[0, 0] = np.clip(beats[0, 0], 90, 135)
            beats[-1, 0] = max(beats[-1, 0], model.size-160)
            lower = 90.
            for i in range(count):
                upper = last_limit - minimum_gap*(count-i-1)
                beats[i, 0] = np.clip(beats[i, 0], lower, upper)
                lower = beats[i, 0] + minimum_gap
        else:
            beats[:, 0] = np.clip(beats[:, 0], 0, model.size-1)
        load, recovery = loads
        for _, contraction, duration in beats:
            load = 0.78*load + 0.22*contraction
            recovery = 0.61*recovery + 0.39*duration
        self._loads = load, recovery
        return beats


import numpy as np
from scipy import linalg


class _MechanicalFit:
    """Fit a sequence of packet pairs with a single load-state trajectory."""

    def __init__(self, model, detected, count, loads):
        self.model = model
        self.count = count
        self.echoes = len(detected) - 2*count
        self.modes = np.asarray(detected, dtype=float)[:, 0].astype(int)
        self.modes = (2*self.modes[:, None] + [0, 1, 0, 1]).ravel()
        self.width = 5*count + 3*self.echoes
        self.initial = np.zeros(self.width)
        load, recovery = loads
        for i in range(count):
            _, c0, a0, q0 = detected[2*i]
            _, c1, a1, q1 = detected[2*i+1]
            g = max((a0 + a1/0.70)*0.5, 0.55)
            a = (a0/g-1)/0.36
            b = (c1-c0-56+5*a)/12
            s = np.clip((a-0.30*load-0.10*recovery)/0.60, -1., 1.)
            d = np.clip((b-0.23*recovery+0.12*load)/0.65, -1., 1.)
            r = c0-15+5*s-2*d-4*load+3*recovery
            p = np.clip((q0*a0 + q1*a1) / max(a0*a0+a1*a1, 0.10), -1., 1.)
            self.initial[5*i:5*i+5] = r, s, d, np.clip(g, 0.78, 1.29), p
            load = 0.78*load + 0.22*s
            recovery = 0.61*recovery + 0.39*d
        for i, (_, c, a, q) in enumerate(detected[2*count:]):
            self.initial[5*count+3*i:5*count+3*i+3] = c, a, q/max(a, 0.1)

        unit = np.eye(self.width)
        jr, js, jd, jg, jp = unit[:5*count].reshape(count, 5, -1).transpose(1, 0, 2)
        jl = np.zeros_like(jr)
        ju = np.zeros_like(jr)
        for i in range(1, count):
            jl[i] = 0.78*jl[i-1] + 0.22*js[i-1]
            ju[i] = 0.61*ju[i-1] + 0.39*jd[i-1]
        self.ja = 0.60*js + 0.30*jl + 0.10*ju
        jb = 0.65*jd + 0.23*ju - 0.12*jl
        jc0 = jr - 5*js + 2*jd + 4*jl - 3*ju
        jc1 = jc0 + 12*jb - 5*self.ja
        self.a0 = 0.30*loads[0]*0.78**np.arange(count) + 0.10*loads[1]*0.61**np.arange(count)
        b0 = 0.23*loads[1]*0.61**np.arange(count) - 0.12*loads[0]*0.78**np.arange(count)
        c0 = 15 + 4*loads[0]*0.78**np.arange(count) - 3*loads[1]*0.61**np.arange(count)
        c1 = c0 + 56 + 12*b0 - 5*self.a0
        echo_jac = unit[5*count:].reshape(self.echoes, 3, self.width)
        self.jcenter = np.vstack((np.stack((jc0, jc1), axis=1).reshape(-1, self.width),
                                  echo_jac[:, 0]))
        self.center_offset = np.r_[np.column_stack((c0, c1)).ravel(), np.zeros(self.echoes)]
        self.jorientation = np.vstack((np.repeat(jp, 2, axis=0), echo_jac[:, 2]))
        self.echo_amp = echo_jac[:, 1]
        self.jg = jg
        constraints = [
            (js, -1., 1., 0.017),
            (jd, -1., 1., 0.020),
            (jg, 0.85, 1.22, 0.009),
            (self.jorientation[::2][:count], -1., 1., 0.012),
            (np.diff(jp, axis=0), -0.29, 0.29, 0.018),
            (jr[[0]], 90., 135., 0.08),
            (jr[[-1]], model.size-160., model.size-125., 0.08),
            (np.diff(jr, axis=0), 108., 235., 0.10),
        ]
        if self.echoes:
            constraints.extend([
                (echo_jac[:, 2], -1., 1., 0.025),
                (self.echo_amp, 0.32, 0.82, 0.020),
            ])
        self.constraint_matrix = np.concatenate([rows/scale
                                                for rows, _, _, scale in constraints])
        self.lower = np.concatenate([np.full(len(rows), low/scale)
                                     for rows, low, _, scale in constraints])
        self.upper = np.concatenate([np.full(len(rows), high/scale)
                                     for rows, _, high, scale in constraints])

    def _physical(self, parameters, jacobian):
        center = self.jcenter @ parameters + self.center_offset
        orientation = self.jorientation @ parameters
        a = 0.36*(self.ja @ parameters + self.a0)
        g = parameters[3:5*self.count:5]
        ratio = np.column_stack((1+a, 0.70*(1-a)))
        amplitude = np.r_[(g[:, None]*ratio).ravel(), self.echo_amp @ parameters]
        if not jacobian:
            return center, amplitude, orientation
        da = 0.36*g[:, None]*self.ja
        jamp = np.stack((ratio[:, 0, None]*self.jg+da,
                         ratio[:, 1, None]*self.jg-0.70*da), axis=1)
        jamp = np.vstack((jamp.reshape(-1, self.width), self.echo_amp))
        return center, amplitude, orientation, jamp

    def packets(self, parameters):
        center, amplitude, orientation = self._physical(parameters, False)
        return np.column_stack((self.modes[::4]//2, center,
                                amplitude, amplitude*orientation))

    def _loss(self, parameters, jacobian, calibration=False):
        physical = self._physical(parameters, jacobian)
        center, amplitude, orientation = physical[:3]
        indices = np.floor(center).astype(int)
        f = center - indices
        rows = (indices[:, None] + [0, 0, 1, 1]).ravel()
        values = np.column_stack((amplitude, amplitude*orientation))
        weights = np.column_stack(((1-f)[:, None]*values, f[:, None]*values)).ravel()
        lag = (rows[:, None] - rows) % self.model.length
        gram = self.model.gram[self.modes[:, None], self.modes, lag]
        statistic = self.model.match[self.modes, rows % self.model.length]
        difference = gram @ weights - statistic
        constraint = self.constraint_matrix @ parameters
        exceedance = constraint - np.clip(constraint, self.lower, self.upper)
        loss = weights @ (difference-statistic) + exceedance @ exceedance
        if not jacobian:
            return loss

        jamp = physical[3]
        jvalue = np.stack((jamp, orientation[:, None]*jamp +
                           amplitude[:, None]*self.jorientation), axis=1)
        jshift = self.jcenter[:, None, :] * values[..., None]
        derivative = np.concatenate(((1-f)[:, None, None]*jvalue-jshift,
                                     f[:, None, None]*jvalue+jshift), axis=1)
        derivative = derivative.reshape(-1, self.width)
        active = self.constraint_matrix[exceedance != 0]
        gradient = derivative.T @ difference + self.constraint_matrix.T @ exceedance
        hessian = derivative.T @ (gram @ derivative) + active.T @ active
        if calibration:
            return gradient, hessian, rows, derivative
        return loss, gradient, hessian

    def refine_calibration(self, parameters):
        model = self.model
        _, covariance, _, _ = model.calibration
        gradient, hessian, indices, derivative = self._loss(
            parameters, True, calibration=True)
        gram, innovation, cross = model.calibration_design(self.packets(parameters))
        # Marginalize the beat parameters so calibration cannot absorb
        # gain or timing changes that are already explained by the beats.
        cross = derivative.T @ cross[self.modes, :, indices % model.length]
        hessian.flat[::self.width+1] += 0.15
        factor = linalg.cho_factor(hessian)
        projected = linalg.cho_solve(factor, cross)
        prior = linalg.solve(covariance, np.eye(len(covariance)), assume_a="pos")
        posterior_factor = linalg.cho_factor(prior + gram - cross.T @ projected)
        posterior = linalg.cho_solve(posterior_factor, np.eye(len(covariance)))
        change = posterior @ (innovation + cross.T @ linalg.cho_solve(factor, gradient))
        updated = parameters - linalg.cho_solve(factor, gradient + cross @ change)
        model.refine_response(change, posterior)
        return self.solve(updated, iterations=8)

    def solve(self, initial, iterations):
        parameters = initial.copy()
        for _ in range(iterations):
            loss, gradient, hessian = self._loss(parameters, True)
            hessian.flat[::self.width+1] += 0.15
            step = linalg.solve(hessian, -gradient, assume_a="pos")
            if np.max(abs(step)) < 0.0004:
                break
            accepted = False
            for fraction in (1., 0.5, 0.25, 0.125, 0.0625, 0.03125):
                candidate = parameters + fraction*step
                if self._loss(candidate, False) < loss:
                    parameters = candidate
                    accepted = True
                    break
            if not accepted:
                break
        return parameters
