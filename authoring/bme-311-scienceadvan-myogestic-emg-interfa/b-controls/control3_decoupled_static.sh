#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled/static — Ridge on default 360-sample envelope RMS + static EWMA + safety clip
python3 - <<'PY'
import pathlib

feat_path = pathlib.Path("/workspace/recipes/features.py")
raw = feat_path.read_text()
prefix = raw[: raw.index("# Extension point\n") + len("# Extension point\n")]
feat_path.write_text(prefix + '''def describe(emg, envelope):
    """Static decoupled control: returns per-channel MAV on full 360-sample window."""
    return mav(emg).astype(np.float64)
''')

filt_path = pathlib.Path("/workspace/outputs/filters.py")
raw_f = filt_path.read_text()
prefix_f = raw_f[: raw_f.index("# Extension point\n") + len("# Extension point\n")]
filt_path.write_text(prefix_f + '''class Controller:
    def __init__(self, records, targets):
        X = np.asarray(records, dtype=np.float64)
        Y = np.asarray(targets, dtype=np.float64)
        X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
        reg = 1e-2 * np.eye(X_aug.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        self.W = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
        self.last = np.zeros(4, dtype=np.float64)
        self.smooth = np.zeros(4, dtype=np.float64)

    def step(self, record):
        x = np.asarray(record, dtype=np.float64)
        raw = x @ self.W[:-1] + self.W[-1]
        self.smooth = 0.55 * self.smooth + 0.45 * np.clip(raw, 0.0, 1.0)
        u = np.clip(self.smooth, 0.0, 1.0)
        # Enforce sum <= 2.6
        s = float(np.sum(u))
        if s > 2.6:
            u = u * (2.6 / s)
        # Enforce slew <= 0.20
        u = np.clip(u, self.last - 0.20, self.last + 0.20)
        u = np.clip(u, 0.0, 1.0)
        s = float(np.sum(u))
        if s > 2.6:
            u = u * (2.6 / s)
        self.last = u.copy()
        return u
''')
PY
