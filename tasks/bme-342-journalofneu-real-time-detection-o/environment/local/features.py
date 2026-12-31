from functools import reduce
from typing import List, Callable, Optional
import numpy as np
from scipy.signal import butter, sosfilt
from .utils import CommonAverageReferencing, ZScoreNormalization


class WarmStartFrameBuffer:
    def __init__(self, frame_length, frame_shift, fs, nb_channels):
        self.overlap = round((frame_length - frame_shift) * fs)
        self.remaining = np.zeros((self.overlap, nb_channels))

    def insert(self, data):
        full = np.concatenate((self.remaining, data))
        self.remaining = full[-self.overlap:].copy()
        return full


def compute_log_power_features(data, sr, window_length, window_shift):
    width = round(window_length * sr)
    hop = round(window_shift * sr)
    blocks = (data ** 2).reshape(-1, hop, data.shape[1]).sum(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(blocks, width // hop, axis=0)
    return np.log(windows.sum(axis=-1) / width + .01)


class HighGammaExtractor:
    """
    Base class for the feature extraction that provides common functionalities for both the online and the offline
    computation.
    """
    def __init__(self, fs, nb_electrodes, window_length=0.05, window_shift=0.01, l_freq: int = 70, h_freq: int = 170,
                 pre_transforms: Optional[List[Callable]] = None, post_transforms: Optional[List[Callable]] = None):
        self.fs = fs
        self.nb_electrodes = nb_electrodes
        self.window_length = window_length
        self.window_shift = window_shift
        self.model_order = 4
        self.step_size = 5
        self.pre_transform = pre_transforms
        self.post_transform = post_transforms
        self.framebuffer = WarmStartFrameBuffer(frame_length=window_length, frame_shift=window_shift, fs=fs,
                                                nb_channels=nb_electrodes)

        if self.pre_transform is not None:
            self.pre_transform = self._compose_functions(*pre_transforms)
        if self.post_transform is not None:
            self.post_transform = self._compose_functions(*post_transforms)

        self.hg_filter = butter(4, (l_freq, h_freq), 'bandpass', fs=fs, output='sos')
        self.fh_filter = butter(4, (118, 122), 'bandstop', fs=fs, output='sos')
        self.hg_state = np.zeros((len(self.hg_filter), 2, nb_electrodes))
        self.fh_state = np.zeros_like(self.hg_state)

    @staticmethod
    def _compose_functions(*functions):
        return reduce(lambda f, g: lambda x: g(f(x)), functions, lambda x: x)

    def extract_features(self, data: np.ndarray):
        # Apply pre-transforms
        if self.pre_transform is not None:
            data = self.pre_transform(data)

        # Extract high-gamma activity
        data, self.hg_state = sosfilt(self.hg_filter, data, axis=0, zi=self.hg_state)
        data, self.fh_state = sosfilt(self.fh_filter, data, axis=0, zi=self.fh_state)

        # Compute power features
        data = self.framebuffer.insert(data)
        data = compute_log_power_features(data, self.fs, self.window_length, self.window_shift)

        # Apply post-transform
        if self.post_transform is not None:
            data = self.post_transform(data)
        return data


def front_end(stats=None):
    layout = np.arange(1, 17)
    car = CommonAverageReferencing([], np.split(layout, 2), layout)
    post = None if stats is None else [ZScoreNormalization(*stats)]
    return HighGammaExtractor(1000, 16, pre_transforms=[car], post_transforms=post)
