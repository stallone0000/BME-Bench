import numpy as np
import torch
import torch.nn as nn
import torch.fft as fft

class Trajectory(nn.Module):

    def __init__(self, alpha=0.5, beta=0.1, epsilon=1e-05):
        super(Trajectory, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.mse_loss = nn.MSELoss()

    def encouraging_loss(self, loss):
        reward = torch.log(1 - torch.exp(-loss) + self.epsilon)
        return loss + self.beta * reward

    def forward(self, pred, target):
        time_loss = self.mse_loss(pred, target)
        time_loss = self.encouraging_loss(time_loss)
        pred_freq = fft.fft(pred.to(torch.float32), dim=-1)
        target_freq = fft.fft(target.to(torch.float32), dim=-1)
        freq_loss = torch.mean(torch.abs(pred_freq - target_freq))
        freq_loss = self.encouraging_loss(freq_loss)
        total_loss = self.alpha * freq_loss + (1 - self.alpha) * time_loss
        return total_loss

    @staticmethod
    def decode(tokens, graph, lead, atlas):
        # BEGIN EDIT
        from scipy.linalg import solve

        def as_array(value):
            return value.detach().cpu().numpy().astype(np.float64)

        kernels = as_array(graph.firstLayer[1].weight[:, 0, 0, :])[:, ::-1]
        adjacency = as_array(graph.get_adj())
        shallow = as_array(graph.GE1.layers[0].linear.weight).T
        deep_first = as_array(graph.GE2.layers[0].linear.weight).T
        deep_last = as_array(graph.GE2.layers[1].linear.weight).T
        readout = as_array(graph.spatialLayer.weight[:, 0, :, 0]).T
        shallow_lead, deep_lead = adjacency @ lead
        direct = readout.T @ lead
        current = kernels[:, 0]
        shallow_current = current[:, None] * shallow
        deep_current = current[:, None] * deep_first
        shallow_jacobian = np.einsum('ci,if->cfi', shallow_lead, shallow_current).reshape(-1, 12)
        deep_jacobian = np.einsum('ci,if->cfi', deep_lead, deep_current).reshape(-1, 12)

        harmonics = np.arange(1, 4)
        atlas_harmonics = np.arange(1, 5)
        rows = np.arange(4)
        lower = np.tile([-28., -6., -30.], 2) + 1e-9
        upper = np.tile([54., 82., 24.], 2) - 1e-9
        max_step, max_change = 7.2 - 1e-9, 1.25 - 1e-9
        braking_steps = np.arange(1., 8.)[:, None]
        braking_distance = max_change * braking_steps * (braking_steps - 1.) / 2.
        sources = np.zeros((len(tokens) + 9, 12))
        result = np.empty((len(tokens), 6))
        state = np.array([0., np.pi, 1., 1.])
        change = np.zeros(4)
        source_map = np.zeros((12, 4))
        identity = np.eye(12)
        direct_jacobian = current[:, None] * direct
        phase_grid = np.arange(96) * (2. * np.pi / 96)
        grid = np.stack((np.cos(phase_grid[:, None] * harmonics),
                         np.sin(phase_grid[:, None] * harmonics)), axis=-1).reshape(-1, 6)

        def motor(parameters, differentiate=False):
            phase = parameters[:2, None] * harmonics
            cosine, sine = np.cos(phase), np.sin(phase)
            wave = np.stack((cosine, sine), axis=-1)
            source = (parameters[2:, None, None] * wave).reshape(12)
            if differentiate:
                derivative = (parameters[2:, None, None] * harmonics[None, :, None] *
                              np.stack((-sine, cosine), axis=-1)).reshape(2, 6)
                source_map[:6, 0] = derivative[0]
                source_map[6:, 1] = derivative[1]
                source_map[:6, 2] = wave[0].reshape(6)
                source_map[6:, 3] = wave[1].reshape(6)
            return source

        def observe(source, history, directions=None):
            filtered = history + source[:, None] * current
            first = shallow_lead @ filtered @ shallow
            middle = deep_lead @ filtered @ deep_first
            last = (adjacency[1] @ np.maximum(middle, 0.)) @ deep_last
            estimate = np.sum(direct * filtered.T, axis=1)
            estimate += 0.5 * np.sum(readout * (np.maximum(first, 0.) +
                                                  np.maximum(last, 0.)), axis=0)
            if directions is None:
                return estimate

            width = directions.shape[1]
            first_derivative = (shallow_jacobian @ directions).reshape(-1, 12, width)
            first_derivative *= (first > 0.)[:, :, None]
            middle_derivative = (deep_jacobian @ directions).reshape(-1, 12, width)
            middle_derivative *= (middle > 0.)[:, :, None]
            last_derivative = adjacency[1] @ middle_derivative.reshape(-1, 12 * width)
            last_derivative = (last_derivative.reshape(-1, 12, width).transpose(0, 2, 1)
                               @ deep_last).transpose(0, 2, 1)
            last_derivative *= (last > 0.)[:, :, None]
            jac = direct_jacobian @ directions
            jac += 0.5 * np.einsum('cf,cfj->fj', readout,
                                    first_derivative + last_derivative)
            return estimate, jac

        def project_source(source, phase_hint):
            blocks = source.reshape(2, 6)
            aligned = blocks @ grid.T
            phase = phase_grid[np.argmax(aligned, axis=1)]
            phase += 2. * np.pi * np.round((phase_hint - phase) / (2. * np.pi))
            for _ in range(3):
                angles = phase[:, None] * harmonics
                wave = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
                tangent = np.stack((-wave[:, :, 1], wave[:, :, 0]), axis=-1)
                products = blocks.reshape(2, 3, 2)
                slope = np.sum(products * tangent * harmonics[None, :, None], axis=(1, 2))
                curvature = np.sum(products * wave * harmonics[None, :, None] ** 2, axis=(1, 2))
                phase += np.clip(slope / np.maximum(curvature, 1e-8), -.12, .12)
            angles = phase[:, None] * harmonics
            wave = np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(2, 6)
            amplitude = np.clip(np.sum(blocks * wave, axis=1) / 3., 0., 1.6)
            return np.r_[phase, amplitude]

        for t, target in enumerate(tokens):
            # Each row is one causal inverse problem, with only the current
            # source unknown. The buffer stores the preceding nine solutions.
            history = sources[t:t+9].T @ kernels[:, :0:-1].T
            predicted = state + change
            if t == 0:
                raw = (target / current).reshape(2, 6)
                aligned = raw @ grid.T
                best = np.argmax(aligned, axis=1)
                predicted = np.r_[phase_grid[best], np.clip(aligned[np.arange(2), best] / 3., .3, 1.6)]
            fit = predicted.copy()
            for _ in range(8):
                estimate, jac = observe(motor(fit, differentiate=True), history, source_map)
                residual = target - estimate
                if np.max(np.abs(residual)) < 3e-7:
                    break
                normal = jac.T @ jac
                normal[rows, rows] += 1e-9
                increment = solve(normal, jac.T @ residual, assume_a='pos', check_finite=False)
                trial = fit + np.clip(increment, [-.55, -.55, -.55, -.55], .55)
                trial[2:] = np.clip(trial[2:], .05, 1.65)
                trial_error = target - observe(motor(trial), history)
                if trial_error @ trial_error > residual @ residual:
                    trial = (fit + trial) * .5
                if np.max(np.abs(trial - fit)) < 5e-8:
                    break
                fit = trial
            source = motor(fit)
            if np.max(np.abs(target - observe(source, history))) > 2e-5 * (1. + np.max(np.abs(target))):
                # An imperfect restored field can still be inverted for the FIR
                # history. Use its harmonic projection for the joint angles.
                for _ in range(5):
                    estimate, jac = observe(source, history, identity)
                    residual = target - estimate
                    if np.max(np.abs(residual)) < 3e-7:
                        break
                    increment = solve(jac.T @ jac + .0003 * identity, jac.T @ residual,
                                      assume_a='pos', check_finite=False)
                    trial = np.clip(source + np.clip(increment, -.8, .8), -1.7, 1.7)
                    trial_error = target - observe(trial, history)
                    if trial_error @ trial_error >= residual @ residual:
                        break
                    source = trial
                fit = project_source(source, fit[:2])
            sources[t+9] = source
            if t:
                change = np.clip(fit - state, [-.2, -.2, -.08, -.08], [.25, .25, .08, .08])
            state = fit
            phase = fit[:2, None] * atlas_harmonics
            basis = np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(2, 8)
            angle = (atlas[:, 0] + fit[2:, None] *
                     np.einsum('si,sij->sj', basis, atlas[:, 1:])).reshape(6)
            if t == 0:
                result[t] = np.clip(angle, lower, upper)
                continue
            previous = result[t-1]
            # Keep enough joint travel to brake at the acceleration limit.
            low_step = np.maximum(-max_step,
                                  np.max((lower - previous - braking_distance) / braking_steps, axis=0))
            high_step = np.minimum(max_step,
                                   np.min((upper - previous + braking_distance) / braking_steps, axis=0))
            if t > 1:
                step = previous - result[t-2]
                low_step = np.maximum(low_step, step - max_change)
                high_step = np.minimum(high_step, step + max_change)
            result[t] = previous + np.clip(angle - previous, low_step, high_step)
        return result
        # END EDIT
