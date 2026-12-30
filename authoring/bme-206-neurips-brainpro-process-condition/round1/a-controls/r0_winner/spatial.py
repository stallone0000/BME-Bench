import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np


class SpatialLearner(nn.Module):
    """
    Extract coarse-to-fine spatial information from EEG
    """

    def __init__(self, C, R, K_fine, K_coarse, dim):
        super().__init__()
        self.fine_grade_spatial_filters = nn.Parameter(torch.FloatTensor(C, K_fine), requires_grad=True)
        nn.init.xavier_uniform_(self.fine_grade_spatial_filters)
        self.coarse_grade_spatial_filters = nn.Parameter(torch.FloatTensor(R, K_coarse), requires_grad=True)
        nn.init.xavier_uniform_(self.coarse_grade_spatial_filters)
        self.activation_fine = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_fine)
        )
        self.activation_coarse = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_coarse)
        )

    def coarse_grade_spatial_learning(self, features, region_idx):
        """
            features: (B, N, D) tensor of batch x N samples x D features
            region_idx: (N,)  tensor of integer region labels (any integers)
            returns:   (B, K_coarse, D) regional bank output
        """
        # remove the "Z" channels
        idx_keep = region_idx != 0
        features = features[:, idx_keep]
        region_idx = region_idx[idx_keep]

        # 1) remap arbitrary labels to [0..R-1]
        unique_region, inv = torch.unique(region_idx, return_inverse=True)
        #   unique_region.shape == (R,), inv.shape == (N,) with values in [0..R-1]

        # 2) make N×R one-hot
        one_hot = F.one_hot(inv, num_classes=unique_region.size(0)).to(features.dtype)  # -> (N, R)

        # 3) sum features into each region: (R, C) x (B, C, D) -> (B, R, D)
        sums = torch.matmul(one_hot.t(), features)

        # 4) counts per region: (N,R).sum(dim=0) -> (R,)
        counts = one_hot.sum(dim=0).unsqueeze(1)  # (R,1)

        # 5) means: (R,D)
        means = sums / counts

        # retrieval coarse-grade spatial kernels and do filtering: (K, R) X (B, R, D) -> (B, K, D)
        output = self.activation_coarse(torch.matmul(self.coarse_grade_spatial_filters[unique_region - 1].T, means))

        return output

    def fine_grade_spatial_learning(self, features, channel_idx):
        # retrieval fine-grade spatial kernels and do filtering: (K, C) X (B, C, D) -> (B, K, D)
        output = self.activation_fine(torch.matmul(self.fine_grade_spatial_filters[channel_idx - 1].T, features))
        return output

    def forward(self, x, channel_idx, region_idx, **kwargs):
        # x: B, K, C, T
        B, K, C, T = x.size()
        x = rearrange(x, 'B K C T -> B C (K T)')
        x_coarse = self.coarse_grade_spatial_learning(
            features=x, region_idx=region_idx
        )
        x_coarse = rearrange(x_coarse, 'B S (K T) -> B (S K) T', K=K, T=T)
        x_fine = self.fine_grade_spatial_learning(
            features=x, channel_idx=channel_idx
        )
        x_fine = rearrange(x_fine, 'B S (K T) -> B (S K) T', K=K, T=T)
        x = torch.cat((x_coarse, x_fine), dim=1)  # -> (B, 2*S*K, T)
        return x


    # Extension point
    def adjoint(self, channel_idx, region_idx):
        """Return the linear synthesis fields on the retained montage."""
        fields = self.fine_grade_spatial_filters.detach().numpy()[channel_idx.numpy() - 1]
        regions = region_idx.numpy()
        grouped = regions != 0
        counts = np.bincount(regions)
        labels = regions[grouped]
        regional = self.coarse_grade_spatial_filters.detach().numpy()
        fields[grouped] += regional[labels - 1] / counts[labels, None]
        return fields

    @staticmethod
    def _mode_precision(dynamics):
        """Build the lower band of the AR(2) innovation precision."""
        first, second, deviation = dynamics.transpose(0, 2, 1)
        n_samples, n_modes = first.shape
        inverse_variance = deviation ** -2
        precision = np.zeros((2 * n_modes + 1, n_samples * n_modes), order="F")
        diagonal = precision[0].reshape(n_samples, n_modes)
        lag_one = precision[n_modes].reshape(n_samples, n_modes)
        lag_two = precision[2 * n_modes].reshape(n_samples, n_modes)
        # Each innovation contributes on its own sample and its in-window lags.
        diagonal[:] = inverse_variance
        diagonal[:-1] += first[1:] ** 2 * inverse_variance[1:]
        diagonal[:-2] += second[2:] ** 2 * inverse_variance[2:]
        lag_one[:-1] = -first[1:] * inverse_variance[1:]
        lag_one[:-2] += second[2:] * first[2:] * inverse_variance[2:]
        lag_two[:-2] = -second[2:] * inverse_variance[2:]
        return precision

    @staticmethod
    def _fit_modes(y, fields, gain, weight, precision):
        """Profile out the sample-wise reference and smooth all eight modes."""
        from scipy.linalg import cholesky_banded, cho_solve_banded

        n_frames, packet_size, _ = y.shape
        n_modes = fields.shape[1]
        reference_weight = weight * gain
        reference_energy = np.sum(reference_weight * gain, axis=1, keepdims=True)
        reference_energy = np.where(reference_energy > 0.0, reference_energy, 1.0)
        reference_average = reference_weight / reference_energy
        field_average = (reference_average * gain) @ fields
        centered = fields - field_average[:, None, :]
        design = gain[:, :, None] * centered
        weighted_design = weight[:, :, None] * design

        information = np.swapaxes(design, 1, 2) @ weighted_design
        band = precision.copy(order="F")
        for lag in range(n_modes):
            lower_diagonal = np.diagonal(information, offset=-lag, axis1=1, axis2=2)
            band[lag].reshape(n_frames, packet_size, n_modes)[:, :, :n_modes - lag] += (
                lower_diagonal[:, None, :]
            )
        factor = cholesky_banded(band, lower=True, check_finite=False)
        rhs = (y @ weighted_design).ravel()
        modes = cho_solve_banded((factor, True), rhs, check_finite=False)
        modes = modes.reshape(n_frames, packet_size, n_modes)
        reference = (y @ reference_average[:, :, None]) - modes @ field_average[:, :, None]
        potential = modes @ fields.T + reference
        residual = y - gain[:, None, :] * potential
        return (modes, potential, residual, factor, design, weighted_design,
                reference_energy, information, band)

    @staticmethod
    def _whiten_gain_design(factor, cross):
        """Apply the inverse Cholesky factor, using cross as scratch space."""
        from scipy.linalg import solve_triangular

        width = factor.shape[0] - 1
        n_rows = cross.shape[0]
        block_size = 4 * width
        # Use small dense triangular solves so all gain derivatives are
        # processed together. Only the preceding width rows couple blocks.
        row, col = np.tril_indices(block_size)
        inside_band = row - col <= width
        row, col = row[inside_band], col[inside_band]
        edge_row, edge_col = np.triu_indices(width)
        coupling = np.zeros((width, width))
        response = np.empty_like(cross)
        for start in range(0, n_rows, block_size):
            end = min(start + block_size, n_rows)
            size = end - start
            keep = row < size
            local = np.zeros((size, size), order="F")
            local[row[keep], col[keep]] = factor[row[keep] - col[keep], start + col[keep]]
            rhs = cross[start:end]
            if start:
                coupling[edge_row, edge_col] = factor[
                    width + edge_row - edge_col, start - width + edge_col
                ]
                edge_size = min(width, size)
                rhs[:edge_size] -= coupling[:edge_size] @ response[start - width:start]
            response[start:end] = solve_triangular(
                local, rhs, lower=True, check_finite=False,
            )
        return response

    @staticmethod
    def _gain_step(potential, residual, factor, weighted_design, gain, weight,
                   reference_energy, clock, coefficients):
        """Take a Gauss–Newton step with the modes and reference profiled out."""
        from scipy.linalg import solve

        n_frames, packet_size, n_leads = potential.shape
        n_modes = weighted_design.shape[-1]
        reference_cross = potential * (weight * gain)[:, None, :]
        frame_hessian = -(reference_cross.swapaxes(1, 2) @ reference_cross)
        frame_hessian /= reference_energy[:, :, None]
        lead_indices = np.arange(n_leads)
        frame_hessian[:, lead_indices, lead_indices] += weight * np.sum(potential ** 2, axis=1)
        hessian = np.empty((2 * n_leads, 2 * n_leads))
        hessian[:n_leads, :n_leads] = frame_hessian.sum(axis=0)
        hessian[:n_leads, n_leads:] = np.einsum("j,jcd->cd", clock, frame_hessian)
        hessian[n_leads:, :n_leads] = hessian[:n_leads, n_leads:].T
        hessian[n_leads:, n_leads:] = np.einsum("j,jcd->cd", clock ** 2, frame_hessian)

        cross = potential[:, :, None, :] * weighted_design.swapaxes(1, 2)[:, None, :, :]
        cross = np.concatenate((cross, cross * clock[:, None, None, None]), axis=-1)
        cross = cross.reshape(n_frames * packet_size * n_modes, 2 * n_leads)
        whitened = SpatialLearner._whiten_gain_design(factor, cross)
        hessian -= whitened.T @ whitened
        gradient = weight * np.sum(potential * residual, axis=1)
        gradient = np.concatenate((gradient.sum(axis=0), clock @ gradient))

        ridge = 12.0
        hessian.flat[::2 * n_leads + 1] += ridge
        gradient -= ridge * coefficients.ravel()
        constraints = np.repeat(np.eye(2), n_leads, axis=0)
        system_rhs = np.column_stack((gradient, constraints))
        solution = solve(hessian, system_rhs, assume_a="pos", check_finite=False)
        step, correction = solution[:, 0], solution[:, 1:]
        step -= correction @ solve(constraints.T @ correction, constraints.T @ step,
                                    assume_a="pos", check_finite=False)
        return step.reshape(2, n_leads)

    @staticmethod
    def _packet_weights(residual, potential, design, gain, weight, information,
                        noise, ar_spectrum, visible, gain_uncertainty, cutoff):
        """Score a packet against the noise and its influence on the smoother."""
        covariance = np.linalg.inv(
            information[:, None, :, :] + ar_spectrum
        ).mean(axis=1)
        gain_weight = weight * gain
        reference_energy = np.sum(gain_weight * gain, axis=1, keepdims=True)
        reference_energy = np.where(reference_energy > 0.0, reference_energy, 1.0)
        leverage = gain * gain_weight / reference_energy
        leverage += weight * np.sum((design @ covariance) * design, axis=2)
        leverage = np.clip(leverage, 0.0, 0.95)
        remaining = 1.0 - leverage
        # Approximate a leave-packet-out comparison, including the uncertainty
        # of the prediction when a lead has few other observations nearby.
        prediction_variance = (
            remaining * (remaining * noise ** 2
                         + leverage / np.maximum(weight, 1e-10))
        )
        prediction_variance += gain_uncertainty ** 2 * np.mean(potential ** 2, axis=1)
        score = np.mean(residual ** 2, axis=1) / prediction_variance
        excess = np.maximum(score / cutoff - 1.0, 0.0)
        return visible / (noise ** 2 * (1.0 + 3.0 * excess ** 2))

    @staticmethod
    def _predictive_weights(y, residual, gain, weight, design, energy, noise, observed,
                            band, factor):
        """Check each received packet against the fit with that packet removed."""
        from scipy.linalg import cholesky_banded
        from scipy.linalg.lapack import dpotrf, dpotri
        from scipy.special import softmax

        n_frames, packet_size, _ = y.shape
        n_modes = design.shape[-1]
        frame_size = n_modes * packet_size
        width = 2 * n_modes
        reverse = np.zeros_like(band)
        for lag in range(width + 1):
            stop = band.shape[1] - lag
            reverse[lag, :stop] = band[lag, :stop][::-1]
        reverse = cholesky_banded(reverse, lower=True, overwrite_ab=True, check_finite=False)
        boundary_row, boundary_col = np.triu_indices(width)
        boundary_lag = width + boundary_row - boundary_col
        lower_row, lower_col = np.tril_indices(width)
        dense_row, dense_col = np.tril_indices(frame_size)
        in_band = dense_row - dense_col <= width
        dense_row, dense_col = dense_row[in_band], dense_col[in_band]
        dense_lag = dense_row - dense_col
        upper_row, upper_col = np.triu_indices(frame_size, k=1)
        time_identity = np.eye(packet_size)
        packet_clock = np.arange(packet_size)
        decay = np.exp(-packet_clock[:, None] / np.array([6.0, 20.0]))
        broad_variance = np.array([2.5, 7.0, 25.0, 150.0, 2500.0])
        log_broad_prior = np.log([0.045, 0.035, 0.025, 0.015, 0.005])
        log_structured_prior = np.log([0.025, 0.025, 0.06])
        reliability = np.r_[1.0, broad_variance ** -1.5, 0.001, 0.001, 0.001]
        weights = np.zeros_like(weight)
        for frame, keep in enumerate(observed):
            if keep.sum() < 2:
                weights[frame, keep] = 1 / noise[0, keep] ** 2
                continue
            start = frame * frame_size
            end = start + frame_size
            local = band[:, start:end].copy(order="F")
            # Eliminate the rest of the window from both sides. An AR(2)
            # precision couples each frame to two samples at either boundary.
            for offset, global_factor, edge in (
                (start, factor, lower_col),
                (band.shape[1] - end, reverse, frame_size - 1 - lower_row),
            ):
                if offset:
                    coupling = np.zeros((width, width))
                    coupling[boundary_row, boundary_col] = global_factor[
                        boundary_lag, offset - width + boundary_col
                    ]
                    schur = coupling @ coupling.T
                    local[lower_row - lower_col, edge] -= schur[lower_row, lower_col]
            dense = np.zeros((frame_size, frame_size), order="F")
            dense[dense_row, dense_col] = local[dense_lag, dense_col]
            root, status = dpotrf(dense, lower=True, overwrite_a=True, clean=False)
            if status:
                raise np.linalg.LinAlgError("Packet marginal precision is not positive definite")
            covariance, status = dpotri(root, lower=True, overwrite_c=True)
            if status:
                raise np.linalg.LinAlgError("Packet marginal covariance is singular")
            covariance[upper_row, upper_col] = covariance[upper_col, upper_row]
            covariance = covariance.reshape(packet_size * frame_size, n_modes) @ design[frame, keep].T
            covariance = covariance.reshape(packet_size, n_modes, packet_size, -1)
            packet_cov = np.einsum("akbl,lk->lab", covariance, design[frame, keep])
            packet_cov += (gain[frame, keep] ** 2 / energy[frame, 0])[:, None, None] * time_identity

            # Leaving out a packet changes both the prediction and its
            # covariance. Compute the predictive likelihood in the scale of
            # the fitted residual so the downdate needs no matrix inverse.
            remaining = time_identity - weight[frame, keep, None, None] * packet_cov
            sensor_variance = noise[0, keep, None, None] ** 2
            residual_cov = remaining @ (packet_cov + sensor_variance * remaining)
            residual_cov = (residual_cov + residual_cov.swapaxes(1, 2)) * 0.5
            root = np.linalg.cholesky(residual_cov + 1e-10 * sensor_variance * time_identity)
            error = residual[frame][:, keep].T[:, :, None]
            expected = remaining @ y[frame][:, keep].T[:, :, None] - error
            templates = np.concatenate((remaining @ decay, expected), axis=2)
            whitened = np.linalg.solve(root, np.concatenate((error, templates), axis=2))
            white_error = whitened[:, :, 0]
            energy_score = np.sum(white_error ** 2, axis=1)
            broad = (energy_score[:, None] * (1 - 1 / broad_variance)
                     - packet_size * np.log(broad_variance)) * 0.5
            broad += log_broad_prior

            # Decaying offsets and attenuation can have a strong directional
            # signature even when their average residual power is modest.
            white_templates = whitened[:, :, 1:] * np.array([18.0, 18.0, 0.4])
            norm = 1 + np.sum(white_templates ** 2, axis=1)
            projection = np.sum(white_templates * white_error[:, :, None], axis=1)
            projection[:, -1] = np.minimum(projection[:, -1], 0.0)
            structured = 0.5 * (projection ** 2 / norm - np.log(norm))
            structured += log_structured_prior
            log_odds = np.column_stack((np.full(keep.sum(), np.log(0.8)), broad, structured))
            probabilities = softmax(log_odds, axis=1)
            weights[frame, keep] = (probabilities @ reliability) / noise[0, keep] ** 2
        return weights

    def recover(self, eeg, visible, fields, dynamics, sigma):
        """Return shared and selected mode traces in calibration order."""
        import scipy.linalg  # Load SciPy's BLAS before setting the thread limit.
        from threadpoolctl import threadpool_limits

        # These repeated small factorizations run faster on one BLAS thread.
        with threadpool_limits(limits=1, user_api="blas"):
            return self._recover_window(eeg, visible, fields, dynamics, sigma)

    def _recover_window(self, eeg, visible, fields, dynamics, sigma):
        n_leads, n_samples = eeg.shape
        n_frames = visible.shape[1]
        packet_size = n_samples // n_frames
        y = np.ascontiguousarray(eeg.T.reshape(n_frames, packet_size, n_leads))
        observed = visible.T
        noise = sigma[None, :]
        clock = np.linspace(-1.0, 1.0, n_frames) if n_frames > 1 else np.zeros(1)
        precision = self._mode_precision(dynamics)

        # Approximate the smoother's local measurement leverage by averaging
        # its stationary frequency response over each packet.
        ar = dynamics.reshape(3, fields.shape[1], n_frames, packet_size).mean(axis=-1)
        frequency = np.exp(-1j * np.linspace(0.0, np.pi, 24))
        ar_response = (1 - ar[0].T[:, None, :] * frequency[None, :, None]
                       - ar[1].T[:, None, :] * frequency[None, :, None] ** 2)
        ar_spectrum = np.maximum((abs(ar_response) / ar[2].T[:, None, :]) ** 2, 1e-12)
        ar_spectrum = ar_spectrum[:, :, None, :] * np.eye(fields.shape[1])

        coefficients = np.zeros((2, n_leads))
        gain = np.ones((n_frames, n_leads))
        weight = observed / noise ** 2
        gain_uncertainty = (0.10, 0.065, 0.035, 0.020, 0.010, 0.005, 0.005)
        for iteration in range(11):
            (_, potential, residual, factor, design, weighted_design, energy,
             information, band) = self._fit_modes(y, fields, gain, weight, precision)
            # Revisit the gain after the held-out packet checks have had time
            # to remove artifacts from the calibration fit.
            if iteration < 7 or iteration == 9:
                step = self._gain_step(potential, residual, factor, weighted_design, gain, weight,
                                       energy, clock, coefficients)
                damping = min(1.0, 0.18 / max(abs(step).max(), 1e-12))
                proposed = coefficients + damping * step
                for _ in range(12):
                    proposed = np.clip(proposed, -0.499, 0.499)
                    proposed -= proposed.mean(axis=1, keepdims=True)
                coefficients = proposed
            if iteration >= 7:
                next_weight = self._predictive_weights(
                    y, residual, gain, weight, design, energy, noise, observed,
                    band, factor,
                )
            else:
                next_weight = self._packet_weights(
                    residual, potential, design, gain, weight, information, noise,
                    ar_spectrum, observed, gain_uncertainty[iteration],
                    2.0 if iteration < 4 else 1.65,
                )
            refresh = 0.95 if iteration >= 7 else 0.75
            weight = (1 - refresh) * weight + refresh * next_weight
            gain = 1 + coefficients[0] + clock[:, None] * coefficients[1]

        modes = self._fit_modes(y, fields, gain, weight, precision)[0]
        modes = np.ascontiguousarray(modes.reshape(n_samples, -1).T)
        shared = fields[:, :4] @ modes[:4]
        selected = fields[:, 4:] @ modes[4:]
        peak = max(abs(modes).max(), abs(shared).max(),
                   abs(selected).max(), abs(shared + selected).max())
        modes *= min(1.0, 999.999 / max(peak, 999.999))
        return modes
