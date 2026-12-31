"""Fixed acquisition stage. Only retained, time-aligned clips reach resolve."""
import numpy as np
from utils_detector import HFOThresholdDetector
from utils_filter import construct_filter, filter_data


def detector():
    return HFOThresholdDetector(sample_freq=2000, filter_freq=[80, 500],
        metric="rms", metric_window=.010, threshold=2.1, peak_threshold=3,
        min_window=.010, max_window=.150, min_gap=.008)


def acquire(raw):
    sos = construct_filter(80, 500, .5, 50, 35, 2000)
    # Independent records, reflected padding, time last. Last-axis reversal supports batching.
    x = np.pad(raw, ((0, 0), (0, 0), (128, 128)), mode="reflect")
    y = filter_data(x, sos)[:, :, 128:-128]
    det = detector()
    rows, origins = [], []
    for i, trace in enumerate(y[:, 0]):
        spans = det.detect_channel(trace)
        bids = [(b-a, -abs(a+b-768), -(a+b)//2) for a,b in spans
                if abs(a+b-768) <= 160]
        if bids:
            rows.append(i)
            origins.append(-max(bids)[2]-256)
    idx = np.asarray(rows, dtype=int)
    off = np.asarray(origins, dtype=int)
    ix = idx[:, None, None], np.arange(3)[:, None], off[:, None, None]+np.arange(512)
    return raw[ix], y[ix], idx, off
