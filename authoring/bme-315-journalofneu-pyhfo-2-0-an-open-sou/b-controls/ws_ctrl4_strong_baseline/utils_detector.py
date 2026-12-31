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
        """Control 4: Strong competent classical multi-channel HFO solver.
        Uses per-clip adaptive reference subtraction (ch2), narrow line-harmonic notching,
        Hilbert envelope Gaussian fitting, narrowband/STFT spectral masking, multi-channel
        dipole correlation, envelope symmetry, broadband/transient rejection, and focal
        bandpass spike detection. (No joint batch subspace unmixing, no spike-ringing
        deconvolution, no parametric chirped-carrier nonlinear fit.)
        """
        from scipy.signal import hilbert, butter, sosfiltfilt, stft, istft
        raw = np.asarray(raw, dtype=np.float64)
        band = np.asarray(band, dtype=np.float64)
        n = raw.shape[0]
        fs = 2000.0
        t = np.arange(512, dtype=np.float64)

        # 1) Remove stationary line harmonics (50/60 Hz multiples in 80-500 Hz) via FFT edge estimation
        freqs = np.fft.rfftfreq(512, d=1.0 / fs)
        line_mask = np.zeros_like(freqs, dtype=bool)
        for base in (50.0, 60.0):
            for k in range(2, 9):
                fk = base * k
                if 80.0 <= fk <= 480.0:
                    line_mask |= (np.abs(freqs - fk) <= 3.0)

        # Clean common-mode per clip using OLS of ch0 and ch1 against ch2 on outer regions
        edge_idx = np.concatenate([np.arange(0, 100), np.arange(412, 512)])
        foc0 = np.zeros((n, 512), dtype=np.float64)
        foc1 = np.zeros((n, 512), dtype=np.float64)
        cm_est = np.zeros((n, 512), dtype=np.float64)

        for i in range(n):
            b0, b1, b2 = band[i, 0], band[i, 1], band[i, 2]
            denom = float(np.dot(b2[edge_idx], b2[edge_idx])) + 1e-8
            a0 = float(np.clip(np.dot(b0[edge_idx], b2[edge_idx]) / denom, 0.2, 2.5))
            a1 = float(np.clip(np.dot(b1[edge_idx], b2[edge_idx]) / denom, 0.2, 2.5))
            # Check if harmonic lines dominate edges and notch if strong
            f0_s = b0 - a0 * b2
            f1_s = b1 - a1 * b2
            F0 = np.fft.rfft(f0_s)
            F1 = np.fft.rfft(f1_s)
            med_pow = float(np.median(np.abs(F0[(freqs >= 90) & (freqs <= 460)]) ** 2)) + 1e-12
            strong_lines = line_mask & ((np.abs(F0) ** 2) > 12.0 * med_pow)
            if np.any(strong_lines):
                F0[strong_lines] *= 0.15
                F1[strong_lines] *= 0.15
                f0_s = np.fft.irfft(F0, n=512)
                f1_s = np.fft.irfft(F1, n=512)
            foc0[i] = f0_s
            foc1[i] = f1_s
            cm_est[i] = a0 * b2

        # 2) Hilbert envelope & Gaussian support estimation on foc0
        env = np.abs(hilbert(foc0, axis=-1))
        gk = np.exp(-0.5 * (np.arange(-12, 13) / 4.5) ** 2)
        gk /= np.sum(gk)
        senv = np.apply_along_axis(lambda a: np.convolve(a, gk, mode="same"), 1, env)

        # Low-freq focal spike signal (8-65 Hz on raw0 - a0_raw * raw2)
        sos_spk = butter(3, [8.0, 65.0], btype="bandpass", fs=fs, output="sos")
        raw_bp = sosfiltfilt(sos_spk, raw, axis=-1)
        sos_hp = butter(3, 5.0, btype="highpass", fs=fs, output="sos")
        raw_hp = sosfiltfilt(sos_hp, raw, axis=-1)

        l_arr = np.zeros(n, dtype=np.float64)
        r_arr = np.zeros(n, dtype=np.float64)
        v_arr = np.zeros((n, 512), dtype=np.float64)

        f_snr = np.zeros(n, dtype=np.float64)
        f_dip = np.zeros(n, dtype=np.float64)
        f_widesp = np.zeros(n, dtype=np.float64)
        f_sym = np.zeros(n, dtype=np.float64)
        f_spec = np.zeros(n, dtype=np.float64)
        f_imp = np.zeros(n, dtype=np.float64)
        f_spk_z = np.zeros(n, dtype=np.float64)
        f_spk_dip = np.zeros(n, dtype=np.float64)

        for i in range(n):
            ci = int(131 + np.argmax(senv[i, 131:382]))
            pk = float(senv[i, ci])
            bg_med = float(np.median(senv[i]))
            bg_mad = float(np.median(np.abs(senv[i] - bg_med))) * 1.4826 + 1e-6
            f_snr[i] = (pk - bg_med) / bg_mad

            # Estimate Gaussian sigma from half-max region around peak
            half_thr = bg_med + 0.5 * max(pk - bg_med, 1e-6)
            li = ci
            while li > 0 and senv[i, li] >= half_thr:
                li -= 1
            ri = ci
            while ri < 511 and senv[i, ri] >= half_thr:
                ri += 1
            fwhm = max(float(ri - li), 16.0)
            sig_s = float(np.clip(fwhm / 2.3548, 14.0, 46.0))
            # Refine center as energy-weighted centroid within +/- 1.5 sigma
            w0 = max(0, int(ci - 1.5 * sig_s))
            w1 = min(512, int(ci + 1.5 * sig_s) + 1)
            wt = np.maximum(senv[i, w0:w1] - bg_med, 0.0) ** 2
            if float(np.sum(wt)) > 1e-9:
                c_ref = float(np.sum(np.arange(w0, w1) * wt) / np.sum(wt))
                c_ref = float(np.clip(np.rint(c_ref), 131, 381))
            else:
                c_ref = float(ci)

            L_est = int(np.rint(c_ref - 2.0 * sig_s))
            R_est = int(np.rint(c_ref + 2.0 * sig_s))
            L_est = int(np.clip(L_est, 0, 492))
            R_est = int(np.clip(R_est, L_est + 20, min(512, L_est + 300)))
            l_arr[i] = float(L_est)
            r_arr[i] = float(R_est)

            # Spatial dipole correlation on [L_est, R_est)
            seg0 = foc0[i, L_est:R_est]
            seg1 = foc1[i, L_est:R_est]
            n0 = float(np.linalg.norm(seg0)) + 1e-9
            n1 = float(np.linalg.norm(seg1)) + 1e-9
            # Polarity-reversed correlation: positive if ch1 is anti-correlated with ch0
            f_dip[i] = float(-np.dot(seg0, seg1) / (n0 * n1))
            # Ratio of focal energy to common-mode energy on raw band
            b0_seg = band[i, 0, L_est:R_est]
            b2_seg = band[i, 2, L_est:R_est]
            f_widesp[i] = float(np.dot(b0_seg, b2_seg) / ((np.linalg.norm(b0_seg) + 1e-9) * (np.linalg.norm(b2_seg) + 1e-9)))

            # Envelope symmetry around c_ref (abrupt onset + exponential decay is asymmetric)
            ci_r = int(c_ref)
            left_sl = senv[i, max(0, ci_r - int(2 * sig_s)) : ci_r]
            right_sl = senv[i, ci_r : min(512, ci_r + int(2 * sig_s))]
            le = float(np.mean(left_sl)) if len(left_sl) > 3 else 0.0
            re = float(np.mean(right_sl)) if len(right_sl) > 3 else 0.0
            # Also measure rise sharpness vs decay
            f_sym[i] = float((le - re) / (le + re + 1e-6))

            # Spectral peakiness in [L_est, R_est)
            win_h = np.hanning(len(seg0))
            spec = np.abs(np.fft.rfft(seg0 * win_h, n=512)) ** 2
            s_sum = float(np.sum(spec)) + 1e-12
            p_idx = int(np.argmax(spec))
            lo_b = max(0, p_idx - 10)
            hi_b = min(len(spec), p_idx + 11)
            f_spec[i] = float(np.sum(spec[lo_b:hi_b]) / s_sum)

            # Raw sharp transient / spike ringing ratio: max |diff(raw_hp)| vs band peak
            d_raw = np.abs(np.diff(raw_hp[i, 0, L_est:R_est] - raw_hp[i, 2, L_est:R_est]))
            f_imp[i] = float((np.max(d_raw) if len(d_raw) else 0.0) / (pk + 1e-6))

            # Waveform recovery: STFT Wiener-masked focal band signal weighted by Gaussian envelope
            # Narrowband filter around estimated center frequency f_hat +/- 65 Hz
            f_hat = float(freqs[p_idx])
            f_lo = max(80.0, f_hat - 65.0)
            f_hi = min(500.0, f_hat + 65.0)
            F_sig = np.fft.rfft(foc0[i])
            taper = np.exp(-0.5 * ((freqs - f_hat) / 55.0) ** 2)
            taper[(freqs < 75.0) | (freqs > 510.0)] = 0.0
            v_nb = np.fft.irfft(F_sig * taper, n=512)
            g_win = np.exp(-0.5 * ((t - c_ref) / (1.35 * sig_s)) ** 2)
            v_arr[i] = v_nb * g_win

            # Focal spike detection around c_ref +/- 24 samples (12 ms)
            r0_b, r1_b, r2_b = raw_bp[i, 0], raw_bp[i, 1], raw_bp[i, 2]
            den_r = float(np.dot(r2_b[edge_idx], r2_b[edge_idx])) + 1e-8
            ar0 = float(np.clip(np.dot(r0_b[edge_idx], r2_b[edge_idx]) / den_r, 0.2, 2.5))
            ar1 = float(np.clip(np.dot(r1_b[edge_idx], r2_b[edge_idx]) / den_r, 0.2, 2.5))
            rf0 = r0_b - ar0 * r2_b
            rf1 = r1_b - ar1 * r2_b
            sa, sb = max(0, ci_r - 26), min(512, ci_r + 27)
            mad_r = float(np.median(np.abs(rf0 - np.median(rf0)))) * 1.4826 + 1e-6
            pk_idx = sa + int(np.argmax(np.abs(rf0[sa:sb])))
            f_spk_z[i] = float(np.abs(rf0[pk_idx]) / mad_r)
            s0_w = rf0[max(0, pk_idx - 10) : min(512, pk_idx + 11)]
            s1_w = rf1[max(0, pk_idx - 10) : min(512, pk_idx + 11)]
            f_spk_dip[i] = float(-np.dot(s0_w, s1_w) / ((np.linalg.norm(s0_w) + 1e-9) * (np.linalg.norm(s1_w) + 1e-9)))

        return {
            "f_snr": f_snr,
            "f_dip": f_dip,
            "f_widesp": f_widesp,
            "f_sym": f_sym,
            "f_spec": f_spec,
            "f_imp": f_imp,
            "f_spk_z": f_spk_z,
            "f_spk_dip": f_spk_dip,
            "l": l_arr,
            "r": r_arr,
            "v": v_arr,
        }
