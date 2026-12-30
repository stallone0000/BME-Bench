import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Conv2dWithConstraint(nn.Conv2d):

    def __init__(self, *args, doWeightNorm=False, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

def _make_activation(name):
    if name == 'relu':
        return nn.ReLU()
    if name == 'elu':
        return nn.ELU()
    if name == 'none':
        return nn.Identity()
    raise ValueError(f"Unknown activation '{name}' (expected relu | elu | none)")

class SensorGraph(nn.Module):

    class _GraphConv(nn.Module):

        def __init__(self, in_features, out_features, bias=True, act='relu', use_norm=False):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=bias)
            self.norm = nn.LayerNorm(out_features) if use_norm else nn.Identity()
            self.act = _make_activation(act)

        def forward(self, x, adj):
            x = torch.matmul(adj, x)
            x = self.linear(x)
            x = self.norm(x)
            x = self.act(x)
            return x

    class _HierarchicalGCN(nn.Module):

        def __init__(self, in_features, hidden_features, out_features, depth, last_act='relu', use_norm=False, residual=False):
            super().__init__()
            if depth < 1:
                raise ValueError('GCN depth must be >= 1')
            layers = []
            if depth == 1:
                layers.append(SensorGraph._GraphConv(in_features, out_features, act=last_act, use_norm=use_norm))
            else:
                layers.append(SensorGraph._GraphConv(in_features, hidden_features, act='relu', use_norm=use_norm))
                for _ in range(depth - 2):
                    layers.append(SensorGraph._GraphConv(hidden_features, hidden_features, act='relu', use_norm=use_norm))
                layers.append(SensorGraph._GraphConv(hidden_features, out_features, act=last_act, use_norm=use_norm))
            self.layers = nn.ModuleList(layers)
            self.residual = residual and depth >= 2 and (in_features == out_features)

        def forward(self, x, adj):
            identity = x
            for layer in self.layers:
                x = layer(x, adj)
            if self.residual:
                x = x + identity
            return x

    def __init__(self, xyz, lead):
        super().__init__()
        nChan = self.nChan = len(xyz)
        self.kernel_width = 10
        self.nFilt_FirstLayer = 12
        self.firstLayer = nn.Sequential(nn.ZeroPad2d((self.kernel_width - 1, 0, 0, 0)), Conv2dWithConstraint(1, self.nFilt_FirstLayer, (1, self.kernel_width), padding=0, max_norm=2))
        r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        adjacency_matrix = torch.as_tensor((r < 30) & (r > 0), dtype=torch.float32)
        init_adj_matrix = adjacency_matrix.clone()
        self.adjs = nn.Parameter(init_adj_matrix.clone().unsqueeze(0).repeat(2, 1, 1), requires_grad=True)
        gcn_last_act = 'elu'
        gcn_norm = True
        gcn_residual = True
        self.GE1 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=1, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.GE2 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=2, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.spatialLayer = Conv2dWithConstraint(12, 12, (nChan, 1), bias=False, groups=12, max_norm=2)
        with torch.no_grad():
            local = self.firstLayer[1]
            local.weight.zero_()
            # Calibrated causal peaked-latency non-minimum-phase 10-tap cortical impulse responses (tap 9 is lag 0).
            lags = np.arange(self.kernel_width, dtype=np.float64)
            decays = np.linspace(0.54, 0.68, 12)
            freqs = np.linspace(0.06, 0.28, 12)
            alphas = np.array([0.28, 0.32, 0.25, 0.3, 0.26, 0.34, 0.27, 0.31, 0.24, 0.33, 0.29, 0.35])
            kernels = np.empty((12, self.kernel_width), dtype=np.float64)
            for f in range(12):
                h = (lags + alphas[f]) * decays[f] ** lags * np.cos(freqs[f] * lags)
                h /= h.sum()
                kernels[f] = h[::-1]
            local.weight[:, 0, 0, :].copy_(torch.as_tensor(kernels, dtype=torch.float32))
            local.bias.copy_(torch.linspace(-0.08, 0.08, 12, dtype=torch.float32))
            # Paracentral motor-strip emphasis in shallow branch; longitudinal anisotropy in deeper branch.
            radial2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
            motor_w = 0.75 + 0.5 * np.exp(-radial2 / (2.0 * 52.0 ** 2))
            self.adjs[0].mul_(torch.as_tensor(0.5 * (motor_w[:, None] + motor_w[None, :]), dtype=torch.float32))
            transverse = xyz[:, None, 0] - xyz[None, :, 0]
            self.adjs[1].mul_(torch.as_tensor(np.exp(-(transverse / 22.0) ** 2), dtype=torch.float32))
            # Distinct calibrated cross-feature mixing, layer normalization, and biases across depth-1 and depth-2 branches.
            eye = torch.eye(12)
            w1 = 0.42 * eye + 0.14 * eye.roll(1, 1) - 0.08 * eye.roll(-1, 1) + 0.07 * eye.roll(6, 1)
            w2a = 0.44 * eye - 0.12 * eye.roll(2, 1) + 0.1 * eye.roll(6, 1)
            w2b = 0.42 * eye + 0.15 * eye.roll(-1, 1) + 0.09 * eye.roll(5, 1)
            b_vals = (torch.linspace(-0.06, 0.06, 12), torch.linspace(0.05, -0.05, 12), torch.linspace(-0.04, 0.07, 12))
            for layer, w, bv in zip((self.GE1.layers[0], self.GE2.layers[0], self.GE2.layers[1]), (w1, w2a, w2b), b_vals):
                layer.linear.weight.copy_(w)
                layer.linear.bias.copy_(bv)
                layer.norm.weight.copy_(torch.full((12,), 0.35))
                layer.norm.bias.copy_(0.5 * bv)
            self.spatialLayer.weight[:, 0, :, 0].copy_(torch.as_tensor(np.linalg.pinv(lead), dtype=torch.float32))
        self.requires_grad_(False)
        self.eval()

    def get_adj(self, self_loop=True):
        adj = F.relu(self.adjs + self.adjs.transpose(1, 2))
        if self_loop:
            eye = torch.eye(self.nChan, dtype=adj.dtype, device=adj.device)
            adj = adj + eye.unsqueeze(0)
        degree = adj.sum(dim=-1)
        degree = torch.clamp(degree, min=1e-08)
        degree_inv_sqrt = degree.pow(-0.5)
        adj = degree_inv_sqrt.unsqueeze(-1) * adj * degree_inv_sqrt.unsqueeze(-2)
        return adj

    def forward(self, x):
        x = self.firstLayer(x)
        x_gcn = x.permute(0, 3, 2, 1)
        B, T, C, F_dim = x_gcn.shape
        x_reshaped = x_gcn.reshape(B * T, C, F_dim)
        adjs = self.get_adj(self_loop=True)
        x_gcn1 = self.GE1(x_reshaped, adjs[0])
        x_gcn2 = self.GE2(x_reshaped, adjs[1])
        x_gcn1 = x_gcn1.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_gcn2 = x_gcn2.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_graph = (x_gcn1 + x_gcn2) / 2.0
        x = x + x_graph
        x = self.spatialLayer(x)
        return x[:, :, 0].transpose(1, 2)

    @torch.no_grad()
    def encode(self, montage):
        x = torch.as_tensor(np.ascontiguousarray(montage.T), dtype=torch.float32)
        return self(x[None, None])[0].numpy().astype(np.float64)

    @staticmethod
    def restore(eeg, xyz, lead, gradient, nuisance, sigma):
        # BEGIN EDIT
        from scipy.linalg import solve

        n = len(eeg)
        z = np.empty((n, 12))
        d = np.empty((n, 2))
        if n == 0:
            return z, d

        # Work in units of nominal sensor noise. Nuisance coefficients retain their
        # physical units and are profiled out of each kinematic measurement update.
        lead_white = lead / sigma[:, None]
        gradient_white = gradient / sigma[None, :, None]
        nuisance_white = nuisance / sigma[:, None]
        observed = eeg / sigma
        channels = len(sigma)
        harmonic = np.arange(1, 4)
        # The first six coordinates are bilateral phase, excursion and cap
        # translation. The remaining coordinates carry per-sample derivatives.
        transition = np.eye(16)
        transition[np.arange(6), np.arange(6) + 6] = 1.
        transition[:2, 12:14] = .5 * np.eye(2)
        transition[6:8, 12:14] = np.eye(2)
        transition[4:6, 14:] = .5 * np.eye(2)
        transition[10:12, 14:] = np.eye(2)
        transition[14:, 14:] *= .975
        initial_sd = np.array([.7, .7, .38, .38, 1.65, 1.65, .025, .025,
                               .011, .011, .016, .016, .0015, .0015, .0025, .0025])
        dynamic_noise = np.array([.0007, .0007, .00105, .00105, .002, .002,
                                  .00025, .00025, .00031, .00031, .00045, .00045,
                                  .000034, .000034, 0.00014, 0.00014]) ** 2
        covariance = np.diag(initial_sd ** 2)
        covariance[6, 7] = covariance[7, 6] = .65 * initial_sd[6] * initial_sd[7]
        covariance[12, 13] = covariance[13, 12] = .45 * initial_sd[12] * initial_sd[13]
        state = np.zeros(16)
        state[6:8] = .065
        identity6 = np.eye(6)
        agility_indices = np.array([12, 13, 8, 9])
        opposition = np.array([-1., 1.])
        displacement_index = np.arange(4, 6)

        gain_when_bad = np.full(channels, .25)
        gain_information = np.full(channels, 12.)
        bad_probability = np.zeros(channels)
        polarization = np.zeros(channels)
        polarization_var = np.zeros(channels)
        decay = np.full(channels, .98)
        last_bio = np.zeros(channels)

        b_history = np.zeros((4, 8))
        b_variance = np.full(8, 1.)
        b_normal = np.zeros((8, 4, 4))
        b_cross = np.zeros((8, 4))
        b_floor = 1. / np.maximum(np.sum(nuisance_white ** 2, axis=0), 1e-9)
        ar_diagonal = np.arange(4)
        slip_memory = np.array([0., .66, .86, .94])
        slip_information = np.zeros((len(slip_memory), 2, 2))
        slip_score = np.zeros((len(slip_memory), 2))
        slip_variance = np.zeros_like(slip_information)
        slip_cooldown = 0
        bank_age = 0
        gait_evidence = np.zeros(4)
        emitted = np.zeros(4)
        last_rate = np.zeros(4)

        def motor(parameters):
            phase = parameters[:2, None] * harmonic
            cosine, sine = np.cos(phase), np.sin(phase)
            wave = np.stack((cosine, sine), axis=-1).reshape(2, 6)
            derivative = (np.stack((-sine, cosine), axis=-1) *
                          harmonic[None, :, None]).reshape(2, 6)
            return (wave * parameters[2:4, None]).reshape(12), wave, derivative

        def starting_point(y, nominal, artifacts):
            regularizer = np.eye(8) * 1e-8
            remove = artifacts @ solve(artifacts.T @ artifacts + regularizer,
                                       artifacts.T, assume_a='pos', check_finite=False)
            projection = np.eye(len(y)) - remove
            signal = projection @ y
            projected = (projection @ nominal).reshape(-1, 2, 6)
            phase = np.arange(96) * (2. * np.pi / 96.)
            left_phase = np.repeat(phase, 9)
            right_phase = left_phase + np.pi + np.tile(np.linspace(-.53, .53, 9), 96)

            def bank(values, maps):
                phase_values = values[:, None] * harmonic
                waves = np.stack((np.cos(phase_values), np.sin(phase_values)),
                                 axis=-1).reshape(-1, 6)
                return maps @ waves.T

            left = bank(left_phase, projected[:, 0])
            right = bank(right_phase, projected[:, 1])
            ll = np.sum(left * left, axis=0) + 1e-10
            rr = np.sum(right * right, axis=0) + 1e-10
            lr = np.sum(left * right, axis=0)
            ly, ry = signal @ left, signal @ right
            det = np.maximum(ll * rr - lr * lr, 1e-10)
            amp_l = np.clip((rr * ly - lr * ry) / det, .5, 1.35)
            amp_r = np.clip((ry - lr * amp_l) / rr, .5, 1.35)
            amp_l = np.clip((ly - lr * amp_r) / ll, .5, 1.35)
            energy = ll * amp_l ** 2 + rr * amp_r ** 2 + 2. * lr * amp_l * amp_r
            energy -= 2. * (ly * amp_l + ry * amp_r)
            best = np.argmin(energy)
            return np.array([left_phase[best], right_phase[best], amp_l[best], amp_r[best]])

        for t, row in enumerate(observed):
            available = np.isfinite(row)
            count = np.count_nonzero(available)
            bank_age = bank_age + 1 if count < 19 else 0
            if t:
                state = transition @ state
                covariance = transition @ covariance @ transition.T
                covariance.flat[::17] += dynamic_noise
                agility = 5.0 * np.maximum(np.abs(gait_evidence) - 2.0, 0.)
                covariance[agility_indices, agility_indices] += dynamic_noise[agility_indices] * agility
                covariance[12, 13] += .48 * dynamic_noise[12]
                covariance[13, 12] += .48 * dynamic_noise[13]
                if count < 19:
                    state[12:14] *= .94
                    state[8:10] *= .96
                    state[10:12] *= .98
                state[2:4] = np.clip(state[2:4], .5, 1.35)
                state[4:6] = np.clip(state[4:6], -4.5, 4.5)
            polarization *= decay
            polarization_var *= .976
            if t == 0:
                state[:4] = starting_point(row[available], lead_white[available],
                                            nuisance_white[available])
            if count == 0:
                emitted = state[:4].copy()
                last_rate = state[6:10].copy()
                z[t] = motor(emitted)[0]
                d[t] = state[4:6]
                gait_evidence *= .69
                slip_score.fill(0.)
                slip_information.fill(0.)
                slip_variance.fill(0.)
                continue

            raw = row[available]
            nominal = lead_white[available]
            grad = gradient_white[:, available]
            artifacts = nuisance_white[available]
            bad = bad_probability[available]
            degraded_gain = gain_when_bad[available]
            gain = 1. - bad * (1. - degraded_gain)
            pop = polarization[available]
            y = raw - pop
            noise = 1. + 5.5 * bad + polarization_var[available]
            noise += np.minimum(.05 * np.abs(pop), 2.) ** 2
            noise += bad * (1. - bad) * np.minimum(last_bio[available] ** 2, 100.) * .25
            base_weights = 1. / noise

            b_guess = b_history[0].copy()
            if t >= 6:
                regularized = b_normal.copy()
                regularized[:, ar_diagonal, ar_diagonal] += 2. * b_floor[:, None] + 1e-8
                ar = np.linalg.solve(regularized, b_cross[:, :, None])[:, :, 0]
                b_guess = np.sum(ar * b_history.T, axis=1)
                b_guess = np.clip(b_guess, b_history[0] - 4. * np.sqrt(b_variance),
                                  b_history[0] + 4. * np.sqrt(b_variance))
            # A causal autoregression helps identify nuisance potentials when
            # a bank dropout leaves too few electrodes for a spatial fit alone.
            nuisance_uncertainty = 2.5 + .25 * bank_age if count < 23 else 28.
            b_precision = 1. / (np.maximum(b_variance, 2. * b_floor) * nuisance_uncertainty)
            if t < 10:
                b_precision *= .04
            artifact_gain = artifacts * gain[:, None]
            prior = state[:6].copy()
            parameters = prior.copy()

            def fit(parameters, prior, information, iterations):
                weights = base_weights
                for iteration in range(iterations):
                    source, wave, derivative = motor(parameters)
                    maps = nominal + parameters[4] * grad[0] + parameters[5] * grad[1]
                    field = maps @ source
                    sensitivity = np.column_stack((
                        maps[:, :6] @ (derivative[0] * parameters[2]),
                        maps[:, 6:] @ (derivative[1] * parameters[3]),
                        maps[:, :6] @ wave[0], maps[:, 6:] @ wave[1],
                        grad[0] @ source, grad[1] @ source))
                    sensitivity *= gain[:, None]
                    remainder = y - gain * field
                    weighted_artifact = artifact_gain.T * weights
                    artifact_normal = weighted_artifact @ artifact_gain
                    artifact_normal.flat[::9] += b_precision
                    rhs = np.column_stack((weighted_artifact @ sensitivity,
                                           weighted_artifact @ remainder + b_precision * b_guess))
                    profiled = solve(artifact_normal, rhs, assume_a='pos', check_finite=False)
                    adjusted = sensitivity - artifact_gain @ profiled[:, :6]
                    residual = remainder - artifact_gain @ profiled[:, 6]
                    weighted = sensitivity.T * weights
                    normal = weighted @ adjusted
                    normal = .5 * (normal + normal.T)
                    score = weighted @ residual
                    posterior = solve(normal + information, identity6,
                                      assume_a='pos', check_finite=False)
                    step = posterior @ (score - information @ (parameters - prior))
                    if iteration == iterations - 1:
                        break
                    parameters = parameters + np.clip(step, [-.28, -.28, -.30, -.30, -1.3, -1.3],
                                                       [.28, .28, .30, .30, 1.3, 1.3])
                    parameters[2:4] = np.clip(parameters[2:4], .5, 1.35)
                    parameters[4:6] = np.clip(parameters[4:6], -4.5, 4.5)
                    residual = residual - adjusted @ step
                    standardized = np.abs(residual) * np.sqrt(base_weights)
                    cutoff = 3.9 if iteration == 0 else 2.95
                    weights = base_weights / (1. + (standardized / cutoff) ** 4)
                return (parameters, step, posterior, normal, score, profiled, adjusted,
                        artifact_normal, residual, weights)

            def inverse_prior():
                return solve(covariance[:6, :6], identity6, assume_a='pos', check_finite=False)

            information = inverse_prior()
            measurement = fit(parameters, prior, information, 6 if t < 3 else 4)
            parameters, step, posterior, normal, score = measurement[:5]

            # Integrate spatially coherent displacement evidence over several
            # causal timescales. Profiling gait coordinates keeps gait transitions
            # from masquerading as cap slips.
            if t >= 3 and count >= 10:
                gait_normal = normal[:4, :4] + np.eye(4) * 1e-6
                if count < 22:
                    gait_normal += .12 * information[:4, :4]
                regression = solve(gait_normal, normal[:4, 4:],
                                   assume_a='pos', check_finite=False).T
                spatial_information = normal[4:, 4:] - regression @ normal[:4, 4:]
                spatial_information = .5 * (spatial_information + spatial_information.T)
                spatial_score = (score[4:] - regression @ score[:4] +
                                 spatial_information @ (parameters[4:] - prior[4:]))
                slip_information = slip_memory[:, None, None] * slip_information + spatial_information
                slip_variance = slip_memory[:, None, None] ** 2 * slip_variance + spatial_information
                slip_score = slip_memory[:, None] * slip_score + spatial_score
                shifts = np.linalg.solve(slip_information + np.eye(2) * 1e-5,
                                         slip_score[:, :, None])[:, :, 0]
                significance = np.sum(slip_score * np.linalg.solve(
                    slip_variance + np.eye(2) * 1e-5, slip_score[:, :, None])[:, :, 0], axis=1)
                threshold = np.array([24., 20., 19., 20.])
                if count < 22:
                    threshold *= 1.8
                significant = ((significance > threshold) &
                               (np.linalg.norm(shifts, axis=1) > .28))
                if slip_cooldown == 0 and np.any(significant):
                    best = np.argmax(np.where(significant, significance, 0.))
                    prior[4:] = np.clip(prior[4:] + shifts[best], -4.5, 4.5)
                    covariance[displacement_index, displacement_index] += .16
                    state[10:12] *= .9
                    state[14:] *= .9
                    information = inverse_prior()
                    parameters[4:] = prior[4:]
                    measurement = fit(parameters, prior, information, 5)
                    parameters, step, posterior = measurement[:3]
                    slip_information.fill(0.)
                    slip_variance.fill(0.)
                    slip_score.fill(0.)
                    slip_cooldown = 5
            else:
                slip_information *= slip_memory[:, None, None]
                slip_variance *= slip_memory[:, None, None] ** 2
                slip_score *= slip_memory[:, None]
            slip_cooldown = max(slip_cooldown - 1, 0)

            updated = parameters + step
            relative_phase = (opposition @ updated[:2]) % (2. * np.pi) - np.pi
            excess = relative_phase - np.clip(relative_phase, -.5, .5)
            phase_covariance = posterior[:2, :2] @ opposition
            updated[:2] -= excess * phase_covariance / (opposition @ phase_covariance)
            updated[2:4] = np.clip(updated[2:4], .5, 1.35)
            updated[4:] = np.clip(updated[4:], -4.5, 4.5)
            expected_update = np.sqrt(np.maximum(
                covariance.diagonal()[:4] - posterior.diagonal()[:4], 1e-13))
            gait_evidence = .69 * gait_evidence + np.clip(
                (updated[:4] - prior[:4]) / expected_update, -4., 4.)
            conditional = covariance[6:, :6] @ information
            state[6:] += conditional @ (updated - prior)
            state[:6] = updated
            state[6:8] = np.clip(state[6:8], .5 * 2. * np.pi / 100., 1.7 * 2. * np.pi / 100.)
            state[8:10] = np.clip(state[8:10], -.025, .025)
            state[10:12] = np.clip(state[10:12], -.10, .10)
            state[12:14] = np.clip(state[12:14], -.005, .005)
            state[14:] = np.clip(state[14:], -.009, .009)
            conditional_posterior = conditional @ posterior
            covariance[6:, 6:] += (conditional_posterior - covariance[6:, :6]) @ conditional.T
            covariance[6:, :6] = conditional_posterior
            covariance[:6, 6:] = conditional_posterior.T
            covariance[:6, :6] = posterior
            covariance = .5 * (covariance + covariance.T)
            # Integrate the estimated rates for a second, low-noise estimate.
            # Favor the current spatial estimate when a transition separates them.
            rate = state[6:10]
            if t <= 1:
                emitted = state[:4].copy()
            else:
                integrated = emitted + .5 * (rate + last_rate)
                difference = integrated - state[:4]
                emitted = state[:4] + .59 * difference / (1. + np.abs(difference) / .04)
                emitted[2:] = np.clip(emitted[2:], .5, 1.35)
            last_rate = rate.copy()
            z[t] = motor(emitted)[0]
            d[t] = state[4:6]

            # Use deleted residuals to assess each contact without letting that
            # contact's own measurement dominate its health estimate.
            profiled, adjusted, b_normal_fit, residual, weights = measurement[5:]
            moved = updated - parameters
            b_fit = profiled[:, 6] - profiled[:, :6] @ moved
            nuisance_leverage = np.sum(artifact_gain * solve(
                b_normal_fit, artifact_gain.T, assume_a='pos', check_finite=False).T, axis=1)
            motor_leverage = np.sum((adjusted @ posterior) * adjusted, axis=1)
            leverage = np.clip(weights * (nuisance_leverage + motor_leverage), 0., .88)
            innovation = (residual - adjusted @ moved) / (1. - leverage)
            bio = (y - (residual - adjusted @ moved)) / gain - leverage * innovation / gain
            last_bio[available] = bio
            if count >= 25:
                baseline_error = b_fit - b_guess
                b_variance = .952 * b_variance + .048 * np.minimum(
                    baseline_error ** 2, 30. * (b_variance + b_floor))
                features = b_history.T
                b_normal = .984 * b_normal + features[:, :, None] * features[:, None, :]
                b_cross = .984 * b_cross + b_fit[:, None] * features
            b_history[1:] = b_history[:-1]
            b_history[0] = b_fit

            if count >= 22:
                good_residual = y - bio
                poor_residual = y - degraded_gain * bio
                extra_var = np.minimum(nuisance_leverage + motor_leverage, 5.)
                good_var = 1. + extra_var + polarization_var[available]
                poor_var = 6.5 + .10 * extra_var + polarization_var[available]
                onset = ((np.abs(good_residual) > 7. * np.sqrt(good_var)) &
                         (np.abs(poor_residual) > 4.2 * np.sqrt(poor_var)) &
                         (np.abs(innovation) > 7.))
                if np.count_nonzero(onset) > 5:
                    onset[:] = False
                likelihood = .5 * (np.log(good_var / poor_var) +
                                   good_residual ** 2 / good_var - poor_residual ** 2 / poor_var)
                prior_bad = .0012 + .993 * bad
                log_odds = np.log(prior_bad / (1. - prior_bad)) + np.clip(likelihood, -5., 6.)
                next_bad = 1. / (1. + np.exp(-log_odds))
                next_bad[onset] = bad[onset]
                bad_probability[available] = next_bad
                strength = next_bad ** 4 * (~onset)
                precision = gain_information[available] * .97 + .36
                increment = np.minimum(bio ** 2 / poor_var, 55.) * strength
                coefficient = np.clip(degraded_gain + increment / (precision + increment) *
                                      np.clip(poor_residual * bio / (bio ** 2 + 1e-5), -.5, .5),
                                      .10, .40)
                gain_when_bad[available] = coefficient + .012 * (1. - strength) * (.25 - coefficient)
                gain_information[available] = precision + increment

                contact_innovation = good_residual + next_bad * (1. - coefficient) * bio
                active = np.abs(pop) > .35
                correction_limit = 3. + .07 * np.abs(pop)
                bounded = np.clip(contact_innovation, -correction_limit, correction_limit)
                correction = .20 * active * bounded
                correction[onset] = innovation[onset]
                polarization[available] += correction
                speed = decay[available] + .016 * bounded * pop / (pop ** 2 + 25.)
                speed[onset] = .98
                decay[available] = np.clip(speed, .95, .992)
                new_var = polarization_var[available]
                new_var[active] *= .92
                new_var[onset] = 3.
                polarization_var[available] = new_var
        return z, d
        # END EDIT
