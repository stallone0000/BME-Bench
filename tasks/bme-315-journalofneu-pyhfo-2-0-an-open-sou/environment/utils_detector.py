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
        """Return one dictionary of batched event features for review."""
        return {"raw": raw, "band": band}
