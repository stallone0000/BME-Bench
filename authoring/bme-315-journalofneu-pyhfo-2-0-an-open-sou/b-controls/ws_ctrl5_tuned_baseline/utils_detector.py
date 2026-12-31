import numpy as np
from scipy import signal
class LocalThresholdDetectorMixin:
    def _window_samples(self, seconds, *, minimum=1):
        return max(int(round(float(seconds) * self.sample_freq)), int(minimum))

    def _coerce_multi_channel_input(self, data, channel_names):
        data = np.asarray(data, dtype=float)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        channel_names = np.asarray(channel_names if np.ndim(channel_names) > 0 else [channel_names], dtype=object)
        if channel_names.size != data.shape[0]:
            channel_names = np.asarray([f"Ch{index + 1}" for index in range(data.shape[0])], dtype=object)
        return data, channel_names

    def _robust_center_scale(self, values):
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return 0.0, 1.0
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center)))
        scale = mad * 1.4826
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = float(np.std(finite))
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
        return center, scale

    def _moving_average(self, values, window_samples):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return np.asarray([], dtype=float)
        window_samples = max(1, int(window_samples))
        kernel = np.ones(window_samples, dtype=float) / float(window_samples)
        return np.convolve(values, kernel, mode="same")

    def _moving_rms(self, values, window_samples):
        return np.sqrt(np.maximum(self._moving_average(np.square(np.asarray(values, dtype=float)), window_samples), 0.0))

    def _moving_line_length(self, values, window_samples):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return np.asarray([], dtype=float)
        diffs = np.abs(np.diff(values, prepend=float(values[0])))
        return self._moving_average(diffs, window_samples)

    def _mask_to_intervals(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.size == 0 or not np.any(mask):
            return np.empty((0, 2), dtype=int)
        padded = np.concatenate([[False], mask, [False]])
        changes = np.diff(padded.astype(int))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        return np.column_stack([starts, ends]).astype(int)

    def _merge_close_intervals(self, intervals, gap_samples):
        intervals = np.asarray(intervals, dtype=int)
        if intervals.size == 0:
            return np.empty((0, 2), dtype=int)
        merged = []
        for start, end in sorted(intervals.tolist()):
            if not merged or start - merged[-1][1] > gap_samples:
                merged.append([int(start), int(end)])
            else:
                merged[-1][1] = max(int(end), merged[-1][1])
        return np.asarray(merged, dtype=int)

    def _filter_by_duration(self, intervals, min_samples, max_samples=None):
        intervals = np.asarray(intervals, dtype=int)
        if intervals.size == 0:
            return np.empty((0, 2), dtype=int)
        durations = intervals[:, 1] - intervals[:, 0]
        keep = durations >= int(min_samples)
        if max_samples is not None:
            keep &= durations <= int(max_samples)
        return intervals[keep]

    def _bandpass_filter(self, values, freq_range):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return values
        finite = np.isfinite(values)
        if not finite.all():
            fill_value = float(np.median(values[finite])) if finite.any() else 0.0
            values = np.where(finite, values, fill_value)
        low, high = [float(value) for value in freq_range]
        nyquist = self.sample_freq / 2.0
        high = min(high, nyquist * 0.99)
        low = max(low, 0.01)
        if low >= high or nyquist <= 0:
            return values
        sos = signal.butter(4, [low, high], btype="bandpass", fs=self.sample_freq, output="sos")
        try:
            return signal.sosfiltfilt(sos, values)
        except ValueError:
            return signal.sosfilt(sos, values)


class HFOThresholdDetector(LocalThresholdDetectorMixin):
    def __init__(
        self,
        *,
        sample_freq,
        filter_freq,
        metric,
        metric_window,
        threshold,
        peak_threshold,
        min_window,
        max_window,
        min_gap,
        n_jobs=1,
        front_num=1,
    ):
        self.sample_freq = float(sample_freq)
        self.filter_freq = list(filter_freq)
        self.metric = str(metric)
        self.metric_window = float(metric_window)
        self.threshold = float(threshold)
        self.peak_threshold = float(peak_threshold)
        self.min_window = float(min_window)
        self.max_window = float(max_window)
        self.min_gap = float(min_gap)
        self.n_jobs = int(n_jobs)
        self.front_num = int(front_num)

    def _metric_values(self, data):
        window_samples = self._window_samples(self.metric_window)
        if self.metric == "line_length":
            return self._moving_line_length(data, window_samples)
        return self._moving_rms(data, window_samples)

    def detect_channel(self, channel_data, *, filtered=True):
        data = np.asarray(channel_data, dtype=float)
        if data.size == 0 or not np.any(np.isfinite(data)):
            return np.empty((0, 2), dtype=int)
        work_data = data if filtered else self._bandpass_filter(data, self.filter_freq)
        metric_values = self._metric_values(work_data)
        metric_center, metric_scale = self._robust_center_scale(metric_values)
        metric_z = (metric_values - metric_center) / metric_scale
        mask = metric_z >= self.threshold

        intervals = self._mask_to_intervals(mask)
        min_samples = self._window_samples(self.min_window, minimum=2)
        max_samples = max(min_samples, self._window_samples(self.max_window, minimum=2))
        gap_samples = self._window_samples(self.min_gap, minimum=1)
        intervals = self._merge_close_intervals(intervals, gap_samples)
        intervals = self._filter_by_duration(intervals, min_samples, max_samples)
        if intervals.size == 0:
            return intervals

        abs_data = np.abs(work_data)
        peak_center, peak_scale = self._robust_center_scale(abs_data)
        peak_level = peak_center + (self.peak_threshold * peak_scale)
        peak_filtered = []
        for start, end in intervals.tolist():
            if np.max(abs_data[start:end]) >= peak_level:
                peak_filtered.append([start, end])
        if not peak_filtered:
            return np.empty((0, 2), dtype=int)
        return np.asarray(peak_filtered, dtype=int)

    def detect_multi_channels(self, data, channel_names, filtered=True):
        data, channel_names = self._coerce_multi_channel_input(data, channel_names)
        event_channel_names = []
        event_intervals = []
        for channel_index, channel_name in enumerate(channel_names):
            intervals = self.detect_channel(data[channel_index], filtered=filtered)
            if len(intervals) == 0:
                continue
            event_channel_names.append(channel_name)
            event_intervals.append(intervals)
        return np.asarray(event_channel_names, dtype=object), event_intervals


    def resolve(self, raw, band):
        from scipy.signal import hilbert, butter, sosfiltfilt
        raw = np.asarray(raw, dtype=np.float64)
        band = np.asarray(band, dtype=np.float64)
        n = raw.shape[0]
        fs = 2000.0
        t = np.arange(512, dtype=np.float64)
        freqs = np.fft.rfftfreq(512, d=1.0 / fs)

        # Estimate batch-level common-mode regression from flanks [0:100] and [412:512]
        flank = np.concatenate([np.arange(0, 100), np.arange(412, 512)])
        b2_f = band[:, 2, flank].ravel()
        b1_f = band[:, 1, flank].ravel()
        b0_f = band[:, 0, flank].ravel()
        den = float(np.dot(b2_f, b2_f)) + 1e-8
        w0_est = float(np.clip(np.dot(b0_f, b2_f) / den, 0.3, 2.2))
        w1_est = float(np.clip(np.dot(b1_f, b2_f) / den, 0.3, 2.2))

        # Batch line-harmonic notch detection on flanks
        F_flank = np.mean(np.abs(np.fft.rfft(band[:, 0, :], axis=-1)) ** 2, axis=0)
        in_band = (freqs >= 85.0) & (freqs <= 470.0)
        med_f = float(np.median(F_flank[in_band])) + 1e-12
        notch_bins = np.zeros_like(freqs, dtype=bool)
        for base in (50.0, 60.0):
            for k in range(2, 9):
                fk = base * k
                if 85.0 <= fk <= 470.0:
                    idx_k = int(np.argmin(np.abs(freqs - fk)))
                    if F_flank[idx_k] > 5.0 * med_f:
                        notch_bins |= (np.abs(freqs - fk) <= 4.0)

        clean_b = band.copy()
        if np.any(notch_bins):
            FB = np.fft.rfft(clean_b, axis=-1)
            FB[:, :, notch_bins] *= 0.05
            clean_b = np.fft.irfft(FB, n=512, axis=-1)

        # Common-mode subtracted channels 0 and 1
        foc0 = clean_b[:, 0, :] - w0_est * clean_b[:, 2, :]
        foc1 = clean_b[:, 1, :] - w1_est * clean_b[:, 2, :]
        # Combine dipole-enhanced search trace
        combo = foc0 - 0.45 * foc1
        env = np.abs(hilbert(combo, axis=-1))
        gk = np.exp(-0.5 * (np.arange(-14, 15) / 5.0) ** 2)
        gk /= np.sum(gk)
        senv = np.apply_along_axis(lambda a: np.convolve(a, gk, mode="same"), 1, env)

        sos_spk = butter(3, [10.0, 75.0], btype="bandpass", fs=fs, output="sos")
        raw_bp = sosfiltfilt(sos_spk, raw, axis=-1)
        r2_f = raw_bp[:, 2, flank].ravel()
        den_r = float(np.dot(r2_f, r2_f)) + 1e-8
        wr0 = float(np.clip(np.dot(raw_bp[:, 0, flank].ravel(), r2_f) / den_r, 0.2, 2.2))
        wr1 = float(np.clip(np.dot(raw_bp[:, 1, flank].ravel(), r2_f) / den_r, 0.2, 2.2))
        rf0_all = raw_bp[:, 0, :] - wr0 * raw_bp[:, 2, :]
        rf1_all = raw_bp[:, 1, :] - wr1 * raw_bp[:, 2, :]

        l_arr = np.zeros(n, dtype=np.float64)
        r_arr = np.zeros(n, dtype=np.float64)
        v_arr = np.zeros((n, 512), dtype=np.float64)
        f_dip = np.zeros(n, dtype=np.float64)
        f_far = np.zeros(n, dtype=np.float64)
        f_spec = np.zeros(n, dtype=np.float64)
        f_skew = np.zeros(n, dtype=np.float64)
        f_imp = np.zeros(n, dtype=np.float64)
        f_amp = np.zeros(n, dtype=np.float64)
        f_spk_z = np.zeros(n, dtype=np.float64)
        f_spk_dip = np.zeros(n, dtype=np.float64)

        for i in range(n):
            ci = int(131 + np.argmax(senv[i, 131:382]))
            pk = float(senv[i, ci])
            bg_med = float(np.median(senv[i, flank]))
            half_thr = bg_med + 0.5 * max(pk - bg_med, 1e-6)
            li = ci
            while li > 0 and senv[i, li] >= half_thr:
                li -= 1
            ri = ci
            while ri < 511 and senv[i, ri] >= half_thr:
                ri += 1
            sig_s = float(np.clip((ri - li) / 2.3548, 15.0, 45.0))
            w0 = max(0, int(ci - 1.8 * sig_s))
            w1 = min(512, int(ci + 1.8 * sig_s) + 1)
            wt = np.maximum(senv[i, w0:w1] - bg_med, 0.0) ** 2
            c_ref = float(np.clip(np.rint(np.sum(np.arange(w0, w1) * wt) / (np.sum(wt) + 1e-12)), 131, 381))
            L_est = int(np.clip(np.rint(c_ref - 2.0 * sig_s), 0, 492))
            R_est = int(np.clip(np.rint(c_ref + 2.0 * sig_s), L_est + 20, min(512, L_est + 300)))
            l_arr[i], r_arr[i] = float(L_est), float(R_est)

            # Analytic projection on Gaussian window around c_ref
            gw = np.exp(-0.5 * ((t - c_ref) / sig_s) ** 2)
            s0 = foc0[i] * gw
            s1 = foc1[i] * gw
            b0 = clean_b[i, 0] * gw
            b2 = clean_b[i, 2] * gw
            e0 = float(np.dot(s0, s0)) + 1e-8
            f_dip[i] = float(-np.dot(s0, s1) / e0)
            f_far[i] = float(np.dot(b0, b2) / (float(np.dot(b0, b0)) + 1e-8))
            f_amp[i] = float(np.sqrt(2.0 * e0 / (float(np.sum(gw**2)) + 1e-8)))

            # Spectral concentration around peak freq
            spec = np.abs(np.fft.rfft(s0, n=512)) ** 2
            p_idx = int(np.argmax(spec))
            f_hat = float(freqs[p_idx])
            f_spec[i] = float(np.sum(spec[max(0, p_idx - 12):min(len(spec), p_idx + 13)]) / (np.sum(spec) + 1e-12))

            # Envelope skewness (abrupt onset + exponential decay -> right tail heavier than left)
            ci_r = int(c_ref)
            left_s = senv[i, max(0, ci_r - int(2.0 * sig_s)):ci_r]
            right_s = senv[i, ci_r:min(512, ci_r + int(2.0 * sig_s))]
            f_skew[i] = float((np.mean(right_s) - np.mean(left_s)) / (np.mean(right_s) + np.mean(left_s) + 1e-6))

            # Raw impulse check
            sa_i, sb_i = max(0, ci_r - 70), min(512, ci_r + 71)
            f_imp[i] = float(np.max(np.abs(np.diff(raw[i, 0, sa_i:sb_i]))))

            # Fixed-frequency Gaussian bandpass + Gaussian envelope waveform estimate (no chirp tracking)
            F0 = np.fft.rfft(foc0[i])
            taper = np.exp(-0.5 * ((freqs - f_hat) / 48.0) ** 2)
            taper[(freqs < 78.0) | (freqs > 505.0)] = 0.0
            v_nb = np.fft.irfft(F0 * taper, n=512)
            v_arr[i] = v_nb * np.exp(-0.5 * ((t - c_ref) / (1.35 * sig_s)) ** 2)

            # Focal spike score
            sa, sb = max(0, ci_r - 25), min(512, ci_r + 26)
            mad_r = float(np.median(np.abs(rf0_all[i, flank] - np.median(rf0_all[i, flank])))) * 1.4826 + 1e-6
            pk_idx = sa + int(np.argmax(np.abs(rf0_all[i, sa:sb])))
            f_spk_z[i] = float(np.abs(rf0_all[i, pk_idx]) / mad_r)
            w_s0 = rf0_all[i, max(0, pk_idx - 10):min(512, pk_idx + 11)]
            w_s1 = rf1_all[i, max(0, pk_idx - 10):min(512, pk_idx + 11)]
            f_spk_dip[i] = float(-np.dot(w_s0, w_s1) / ((np.linalg.norm(w_s0) + 1e-9) * (np.linalg.norm(w_s1) + 1e-9)))

        return dict(dip=f_dip, far=f_far, spec=f_spec, skew=f_skew, imp=f_imp, amp=f_amp,
                    spk_z=f_spk_z, spk_dip=f_spk_dip, l=l_arr, r=r_arr, v=v_arr)
