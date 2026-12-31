#!/usr/bin/env bash
# Control 3: decoupled-naive (0.5Hz HPF + 50/60 notch + Einthoven LS, no gain/dropout/transient/subspace, naive features)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

p = Path("/workspace/ecg_data.py").read_text()
head = p[:p.index("def restore(")]
body = '''def restore(raw, standardized, marks):
    sig = raw.astype(np.float64).copy()
    sig = _hpf(sig)
    for f in _NOTCHES:
        sig = _notch(sig, f)
    # Naive least-squares Einthoven projection without gain or dropout handling
    M = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-0.5, -0.5],
        [1.0, -0.5],
        [-0.5, 1.0],
    ], dtype=np.float64)
    P = M @ np.linalg.pinv(M)
    sig[:6] = P @ sig[:6]
    B = len(marks)
    out = np.empty((B, 12, 156), dtype=np.float64)
    for b, m in enumerate(marks):
        s = int(m) - 60
        out[b] = sig[:, s:s+156]
    return np.clip(out, -5.0, 5.0)
'''
Path("/workspace/ecg_data.py").write_text(head + body)

p2 = Path("/workspace/ecg_loss.py").read_text()
head2 = p2[:p2.index("def encode(")]
body2 = '''def encode(beats):
    # Naive beat-mean summary statistics
    mean_b = beats.mean(axis=1)  # (N, 12, 156)
    qrs = mean_b[:, :, 42:81]
    f1 = np.concatenate([qrs[:, :6].mean(axis=-1), qrs[:, :6].max(axis=-1)], axis=1)
    f2 = np.concatenate([qrs[:, 6:].mean(axis=-1), qrs[:, 6:].std(axis=-1)], axis=1)
    return np.clip(f1, -10.0, 10.0), np.clip(f2, -10.0, 10.0)
'''
Path("/workspace/ecg_loss.py").write_text(head2 + body2)
PY
