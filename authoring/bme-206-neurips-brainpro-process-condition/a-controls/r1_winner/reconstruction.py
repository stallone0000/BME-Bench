"""Frame-local inference for the delayed, masked recording model."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits


_FRAME = 20
_MODES = 9  # Eight source modes and the common reference.
_HISTORY = 2 * _MODES
_SIGNAL = (_FRAME + 2) * _MODES
_SAMPLE = np.arange(_FRAME)
_PILOT_TIME = np.arange(-2, _FRAME)
_PILOT = (22 * np.cos(np.pi * _PILOT_TIME / 2)
          + 18 * np.sin(4 * np.pi * _PILOT_TIME / 5))
# Both pilot tones repeat every 20 samples.
_PILOT_TAPS = np.array([_PILOT[2 - lag:22 - lag] for lag in range(3)])
# Remove the bulk of the source and reference spectrum for packet screening.
_HIGH = np.sqrt(2 / _FRAME) * np.cos(
    np.pi / _FRAME * (0.5 + _SAMPLE[:, None]) * np.arange(6, _FRAME)
)
_PILOT_DESIGN = np.stack((_PILOT_TAPS[:2],
                          _PILOT_TAPS[1:] - _PILOT_TAPS[:2]), axis=-1)
_HIGH_PILOT = _HIGH.T @ _PILOT_DESIGN
_CONTACT = np.linalg.qr(np.column_stack((np.ones(_FRAME),
                                        np.exp(-_SAMPLE / 8))))[0]


def _inverse_pair(matrix):
    """Invert a batch of symmetric positive definite two-by-two matrices."""
    a = matrix[..., 0, 0]
    b = matrix[..., 0, 1]
    d = matrix[..., 1, 1]
    inverse = np.empty_like(matrix)
    inverse[..., 0, 0] = d
    inverse[..., 1, 1] = a
    inverse[..., 0, 1] = inverse[..., 1, 0] = -b
    return inverse / (a * d - b * b)[..., None, None]


class Reconstruction:
    """Track one montage's source boundary and instrument state."""

    def __init__(self, channels):
        self.channels = channels
        self.frame = 0
        self.prior_mean = np.zeros(_HISTORY + channels)
        self.prior_cov = np.diag(np.r_[np.full(_HISTORY, 1e-5),
                                       np.full(channels, 32.0 ** 2)])
        self.gain = np.ones(channels)
        self.delay = np.ones(channels)
        self.instrument_cov = np.broadcast_to(
            np.diag([0.16 ** 2, 0.55 ** 2]), (channels, 2, 2)
        ).copy()
        self.last_seen = np.full(channels, -1)
        self.previous_output = np.zeros(8)
        self.prior_indices = np.r_[np.arange(_HISTORY), _SIGNAL + np.arange(channels)]
        self.final_indices = np.arange(_SIGNAL - _HISTORY, _SIGNAL + channels)
        current = (_SAMPLE[:, None] + 2) * _MODES + np.arange(_MODES)
        self.ar_indices = [current, current - _MODES, current - 2 * _MODES]

    def _screen(self, data, sigma, leads, analog=None):
        high = data @ _HIGH
        if analog is None:
            templates = np.broadcast_to(_HIGH_PILOT, (len(leads), 2, 14, 2))
        else:
            taps = np.stack([analog[:, 2 - lag:22 - lag] for lag in range(3)],
                            axis=1)
            templates = _HIGH.T @ np.stack((taps[:, :2], taps[:, 1:] - taps[:, :2]),
                                            axis=-1)
        transpose = templates.swapaxes(-2, -1)
        gram = transpose @ templates
        cross = (transpose @ high[:, None, :, None])[..., 0]
        pilot_fit = (_inverse_pair(gram) @ cross[..., None])[..., 0]
        pilot_gain = np.clip(pilot_fit[..., 0], 0.65, 1.35)
        pilot_tap = np.clip(pilot_fit[..., 1], 0, pilot_gain)
        pilot_fit = np.stack((pilot_gain, pilot_tap), axis=-1)
        err = high[:, None, :] - (templates @ pilot_fit[..., None])[..., 0]
        rss = np.sum(err ** 2, axis=-1)
        screen_var = sigma ** 2 + 1.25 ** 2 if analog is None else sigma ** 2 + 0.65 ** 2
        best = np.argmin(rss, axis=1)
        rows = np.arange(len(leads))
        excess = np.maximum(0, rss[rows, best] / 12 - screen_var)
        # A noisy packet can still carry some information, but should not set
        # the trajectory or update the device calibration.
        ratio = rss[rows, best] / (12 * screen_var)
        fault = np.clip((ratio - 2.15) / 1.2, 0, 1)

        gain = self.gain[leads]
        delay = self.delay[leads]
        cov = self.instrument_cov[leads].copy()
        # An unobserved reset can have occurred during a gap.
        gap = self.frame - self.last_seen[leads]
        ever_seen = self.last_seen[leads] >= 0
        segment = np.arange(2)
        prior = np.stack((np.broadcast_to(gain[:, None], (len(leads), 2)),
                          gain[:, None] * (delay[:, None] - segment)), axis=-1)
        jacobian = np.zeros((len(leads), 2, 2, 2))
        jacobian[..., 0, 0] = 1
        jacobian[..., 1, 0] = delay[:, None] - segment
        jacobian[..., 1, 1] = gain[:, None]
        tap_cov = jacobian @ cov[:, None] @ jacobian.swapaxes(-2, -1)
        change = pilot_fit - prior
        metric = _inverse_pair(tap_cov + screen_var[:, None, None, None]
                               * _inverse_pair(gram))
        distance = (change[..., None, :] @ metric @ change[..., :, None])[..., 0, 0]

        # Compare the tracked and reset hypotheses. Test both interpolation
        # segments, including the shared endpoint at a one-sample delay.
        reset_cost = np.maximum(7, 13 - 2 * np.log(np.maximum(1, gap)))
        tracked_cost = rss / screen_var[:, None] + distance
        reset_score = rss / screen_var[:, None] + reset_cost[:, None]
        score = np.where(ever_seen[:, None], np.minimum(tracked_cost, reset_score),
                         rss / screen_var[:, None])
        branch = np.argmin(score, axis=1)
        reset = (~ever_seen) | (tracked_cost[rows, branch] > reset_score[rows, branch])
        # After a reset, use a broad physical prior for that segment. The
        # pilot samples themselves enter only once in the waveform fit.
        prior[reset, :, 0] = 1
        prior[reset, :, 1] = 0.5
        tap_cov[reset] = np.diag([0.17 ** 2, 0.31 ** 2])
        initial = pilot_fit[rows, branch]
        if analog is None:
            # Favor the tracked calibration when the current packet is noisy.
            mix = np.where(reset, 0, 0.8 - 0.6 * fault)
            initial = ((1 - mix[:, None]) * initial
                       + mix[:, None] * prior[rows, branch])
            initial[:, 1] = np.clip(initial[:, 1], 0, initial[:, 0])
        return (branch, initial, prior[rows, branch], tap_cov[rows, branch],
                fault, excess)

    def _source_prior(self, dynamics):
        # The current frame's AR equations link its 20 samples to the two
        # carried samples. Baselines share that boundary's joint covariance.
        size = _SIGNAL + self.channels
        precision = np.zeros((size, size))
        information = np.zeros(size)
        inverse = cho_solve(cho_factor(self.prior_cov, check_finite=False),
                            np.eye(len(self.prior_mean)), check_finite=False)
        indices = self.prior_indices
        precision[np.ix_(indices, indices)] = inverse
        information[indices] = inverse @ self.prior_mean

        process = np.empty((3, _FRAME, _MODES))
        process[:, :, :8] = dynamics.transpose(0, 2, 1)
        process[:, :, 8] = np.array([1.85, -0.855, 1.12])[:, None]
        if self.frame == 0:
            # A pulse already in progress may have a nonzero value at time
            # zero even though the analog prehistory contains only the pilot.
            process[:, 0, 8] = (0, 0, 13)
            process[:, 1, 8] = (1, 0, 1.5)
        coeff = (np.ones((_FRAME, _MODES)), -process[0], -process[1])
        weight = 1 / process[2] ** 2
        for i, left in enumerate(self.ar_indices):
            for j, right in enumerate(self.ar_indices):
                precision[left, right] += weight * coeff[i] * coeff[j]
        return precision, information

    def _fit(self, data, leads, mixing, sigma, instrument, source_prior, analog,
             extra_variance, contact_variance, posterior):
        branch, initial, prior, cov = instrument[:4]
        count = len(leads)
        size = _SIGNAL + self.channels
        rows = np.arange(count)[:, None]
        earlier = _SAMPLE[None, :] + 2 - branch[:, None]
        taps = np.stack((initial[:, 0] - initial[:, 1], initial[:, 1]), axis=-1)
        design = np.zeros((count, _FRAME, size))
        modes = np.arange(_MODES)
        design[rows[:, :, None], _SAMPLE[None, :, None],
               earlier[:, :, None] * _MODES + modes] = (
                   taps[:, 0, None, None] * mixing[:, None, :]
               )
        design[rows[:, :, None], _SAMPLE[None, :, None],
               (earlier[:, :, None] - 1) * _MODES + modes] = (
                   taps[:, 1, None, None] * mixing[:, None, :]
               )
        design[rows, _SAMPLE, _SIGNAL + leads[:, None]] = 1
        now = analog[rows, earlier]
        before = analog[rows, earlier - 1]
        calibration = np.stack((now, before - now), axis=-1)
        target = (data - (taps[:, 0, None] * _PILOT[earlier]
                          + taps[:, 1, None] * _PILOT[earlier - 1])
                  - (calibration @ (prior - initial)[..., None])[..., 0])

        sd = np.sqrt(sigma ** 2 + extra_variance)
        # Contact faults can change the packet offset or add a decay. Give
        # those directions their own variance so they cannot move a baseline
        # or a slow mode simply by persisting throughout the packet.
        shrink = 1 - sd[:, None] / np.sqrt(sd[:, None] ** 2 + contact_variance)
        contact = _CONTACT.T[None, :, :] * shrink[:, :, None]
        raw_target = target
        raw_calibration = calibration
        design -= _CONTACT @ (contact @ design)
        design /= sd[:, None, None]
        target = (target - (_CONTACT @ (contact @ target[..., None]))[..., 0])
        target /= sd[:, None]
        calibration = (calibration - _CONTACT @ (contact @ calibration))
        calibration /= sd[:, None, None]

        # Eliminate the packet gain and delay corrections before factoring the
        # global system. Keep their coupling to recover their marginal moments.
        transform = calibration.swapaxes(-2, -1)
        cal_cov = _inverse_pair(_inverse_pair(cov) + transform @ calibration)
        cal_chol = np.linalg.cholesky(cal_cov)
        transform = cal_chol.swapaxes(-2, -1) @ transform
        coupling = (transform @ design).reshape(2 * count, size)
        offset = (transform @ target[..., None]).reshape(2 * count)
        design = design.reshape(count * _FRAME, size)
        precision, information = source_prior
        precision = precision + design.T @ design - coupling.T @ coupling
        information = information + design.T @ target.ravel() - coupling.T @ offset
        factor = cho_factor(precision, check_finite=False)
        state = cho_solve(factor, information, check_finite=False)
        standardized = offset - coupling @ state
        estimates = prior + (cal_chol @ standardized.reshape(count, 2, 1))[..., 0]

        if posterior:
            coupling_rhs = coupling.T
            rhs = np.zeros((size, len(self.final_indices) + 2 * count), order="F")
            rhs[self.final_indices, np.arange(len(self.final_indices))] = 1
            rhs[:, len(self.final_indices):] = coupling_rhs
            solved = cho_solve(factor, rhs, overwrite_b=True, check_finite=False)
            boundary_cov = solved[self.final_indices, :len(self.final_indices)]
            correction = (coupling.reshape(count, 2, size) @
                          solved[:, len(self.final_indices):].T.reshape(count, 2, size)
                          .swapaxes(-2, -1))
            instrument_cov = (cal_chol @ (np.eye(2) + correction)
                              @ cal_chol.swapaxes(-2, -1))
            return state, estimates, boundary_cov, instrument_cov

        source = mixing @ state[:_SIGNAL].reshape(-1, _MODES).T
        fitted = (taps[:, 0, None] * source[rows, earlier]
                  + taps[:, 1, None] * source[rows, earlier - 1]
                  + state[_SIGNAL + leads, None])
        residual = (raw_target - fitted
                    - (raw_calibration @ (estimates - prior)[..., None])[..., 0])
        return state, estimates, residual

    def recover(self, eeg, visible, fields, dynamics, sigma):
        # Small dense systems are faster on one BLAS thread and have a
        # repeatable reduction order irrespective of the host's defaults.
        with threadpool_limits(limits=1, user_api="blas"):
            return self._recover(eeg, visible, fields, dynamics, sigma)

    def _recover(self, eeg, visible, fields, dynamics, sigma):
        self.instrument_cov += np.diag([0.005 ** 2, 0.009 ** 2])
        leads = np.flatnonzero(visible[:, 0])
        data = eeg[leads]
        noise = sigma[leads]
        mixing = np.column_stack((fields[leads], np.ones(len(leads))))
        source_prior = self._source_prior(dynamics)
        initial = self._screen(data, noise, leads)
        extra = initial[4] * (20 + initial[5]) + 100 * initial[4] ** 4
        contact = (initial[4] ** 2 * 2400)[:, None] * np.array([1, 0.4])
        pilot = np.broadcast_to(_PILOT, (len(leads), len(_PILOT)))
        state, estimate, residual = self._fit(
            data, leads, mixing, noise, initial, source_prior, pilot, extra, contact, False
        )

        # The pilot initializes the taps. Refitting around the inferred
        # analog waveform accounts for the gain and delay acting on both the
        # reference and the sources.
        instrument = initial
        for final in (False, True):
            analog = mixing @ state[:_SIGNAL].reshape(-1, _MODES).T + _PILOT
            refined = self._screen(data, noise, leads, analog)
            branch, taps, _, _, fault, excess = refined
            same_branch = branch == instrument[0]
            taps[same_branch] = estimate[same_branch]
            taps[:, 0] = np.clip(taps[:, 0], 0.65, 1.35)
            taps[:, 1] = np.clip(taps[:, 1], 0, taps[:, 0])

            # A large residual can also expose corruption with appreciable
            # low-frequency energy, such as a contact transient.
            residual_power = np.mean(residual ** 2, axis=1)
            unexplained = np.maximum(0, residual_power - 2.8 * noise ** 2 - 3)
            extra = fault * (24 + excess) + 120 * fault ** 4
            contact = (fault ** 2 * 3000 + 10 * unexplained)[:, None] * np.array([1, 0.4])
            result = self._fit(
                data, leads, mixing, noise, refined, source_prior, analog, extra, contact, final
            )
            if final:
                state, estimate, boundary_cov, instrument_cov = result
            else:
                state, estimate, residual = result
            instrument = refined

        good = (extra < 9) & (unexplained < 12) & (estimate[:, 0] > 0.55)
        calibrated = leads[good]
        gain = np.clip(estimate[good, 0], 0.65, 1.35)
        fraction = np.clip(estimate[good, 1] / gain, 0, 1)
        self.gain[calibrated] = gain
        self.delay[calibrated] = branch[good] + fraction
        jacobian = np.zeros((len(gain), 2, 2))
        jacobian[:, 0, 0] = 1
        jacobian[:, 1, 0] = -fraction / gain
        jacobian[:, 1, 1] = 1 / gain
        self.instrument_cov[calibrated] = (
            jacobian @ instrument_cov[good] @ jacobian.swapaxes(-2, -1)
        )
        self.last_seen[calibrated] = self.frame

        self.prior_mean = state[self.final_indices]
        self.prior_cov = (boundary_cov + boundary_cov.T) * 0.5
        self.prior_mean[_HISTORY:] *= 0.999
        self.prior_cov[_HISTORY:, :] *= 0.999
        self.prior_cov[:, _HISTORY:] *= 0.999
        baseline_indices = _HISTORY + np.arange(self.channels)
        self.prior_cov[baseline_indices, baseline_indices] += 0.82 ** 2

        waveform = state[:_SIGNAL].reshape(-1, _MODES)
        output = waveform[2:, :8].T.copy()
        if self.frame:
            # Use the newly estimated increment across the boundary, then
            # fade the difference from the committed endpoint.
            revision = waveform[1, :8] - self.previous_output
            output -= revision[:, None] * np.exp(-_SAMPLE / 3.5)
        shared = fields[:, :4] @ output[:4]
        selected = fields[:, 4:] @ output[4:]
        peak = np.maximum.reduce([np.max(np.abs(values), axis=0)
                                  for values in (output, shared, selected,
                                                 shared + selected)])
        output *= 999 / np.maximum(999, peak)
        self.previous_output = output[:, -1].copy()
        self.frame += 1
        return output
