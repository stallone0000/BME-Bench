import numpy as np
import torch
from pulse import instrument
from spatial import WeightMapGenerator

__all__ = ["instrument", "WeightMapGenerator", "apply", "read_map", "read_signal"]


def checked(a, shape):
    if type(a) is not np.ndarray or a.shape != shape or a.dtype not in (np.float32, np.float64):
        raise ValueError(f"Expected floating array of shape {shape}")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite array")
    return a.astype(np.float64)


def apply(front, codec, rgb, reference, response, lag, *, epoch=0, command=None, hold=None, blur=None):
    front.epoch = epoch
    front.command = np.zeros(300) if command is None else command
    front.hold = np.zeros(300) if hold is None else hold
    front.blur = np.zeros(300) if blur is None else blur
    traces, logits = front.measure(rgb, reference, response, lag)
    traces = checked(traces, (300, 8, 8))
    logits = checked(logits, (8, 8))
    gain = read_map(front, logits, reference)
    signal = checked(codec.estimate(traces, gain, lag), (300,))
    return logits, signal


def read_map(front, logits, reference):
    with torch.no_grad():
        gate = front(torch.tensor(logits, dtype=torch.float32)[None, None, None])
    return np.where(reference, 0.0, 12.0 * gate[0].double().numpy())


def read_signal(codec, x):
    if not 1e-6 <= x.std() <= 1e6 or np.max(abs(x)) > 1e7:
        raise ValueError("Pulse outside instrument input range")
    with torch.no_grad():
        wave, scores, _ = codec(torch.tensor((x - x.mean()) / x.std(), dtype=torch.float32)[None])
    y = wave[0].double().numpy()
    if not np.isfinite(y).all() or y.std() < 1e-6:
        raise ValueError("Degenerate reconstruction")
    return (y - y.mean()) / y.std(), scores.argmax(1).numpy()
