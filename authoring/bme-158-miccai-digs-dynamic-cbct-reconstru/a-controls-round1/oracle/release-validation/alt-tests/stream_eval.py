"""Causal acquisition replay, independent from the file-based reconstruction."""
import numpy as np
from scipy.ndimage import map_coordinates


def preview(lines, shifts, pitch):
    # Evaluate the nominal central rays on the displaced detector.
    _, h, w = lines.shape
    y, x = np.mgrid[4:h-4, 4:w-4]
    return np.stack([map_coordinates(p, [y+dv, x-du], order=1, mode="nearest")
                     for p, (du, dv) in zip(lines, shifts / pitch)])


def stream_scan(scan, gt):
    from cbct4d.panel import PanelStream

    stream = PanelStream(scan['mix'].copy())
    frames, offsets = [], []
    for i in range(len(scan['angles'])):
        args = [scan[k][i].copy() for k in
                ('projections','invalid','gauge','monitor','soft','scatter','retain')]
        mono, shift = stream.step(*args)
        for arr, shape in [(mono, args[0].shape), (shift, (2,))]:
            assert isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.shape == shape
            assert np.isfinite(arr).all()
        assert mono.min() >= 0 and np.abs(shift).max() <= 16
        frames.append(mono.copy())
        offsets.append(shift.copy())
    lines, shifts = np.stack(frames), np.stack(offsets)
    ref = preview(gt['clean'], gt['shift'], scan['dDetector'])
    pred = preview(lines, shifts, scan['dDetector'])
    return lines, shifts, float(np.mean(np.abs(ref-pred), dtype=np.float64))
