"""Control 3 (decoupled-static-naive) panel.py: ignores lag, scatter, beam-hardening, and outliers."""
import numpy as np


class PanelStream:
    def __init__(self, mix):
        self.mix = np.asarray(mix, dtype=np.float32)
        j = np.arange(8, dtype=np.float64)
        self.A = np.stack([np.cos(j * np.pi / 8.0), np.sin(j * np.pi / 8.0)], axis=-1)
        self.pinv = np.linalg.pinv(self.A)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        # Naive OLS gauge (no outlier rejection), ignores lag/scatter/beam-hardening/gain
        shift = np.clip(self.pinv @ np.asarray(gauge, dtype=np.float64), -16.0, 16.0).astype(np.float32)
        p = np.asarray(projections, dtype=np.float32).copy()
        inv = np.asarray(invalid, dtype=bool)
        if np.any(inv):
            med = float(np.median(p[~inv])) if np.any(~inv) else 0.0
            p[inv] = med
        mono = np.maximum(p / 1.05, 0.0).astype(np.float32)
        return mono, shift
