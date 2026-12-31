#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled / static / naive — raw intensity prototypes + static proportional dose scaling
python3 - <<'PY'
import pathlib

proto_path = pathlib.Path("/workspace/prototype.py")
proto_hdr = proto_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
proto_body = '''import numpy as np
from scipy.ndimage import gaussian_filter


def encode(ct, marks, spacing, boundary):
    s1 = gaussian_filter(ct.astype(np.float64), sigma=1.0)
    s2 = gaussian_filter(ct.astype(np.float64), sigma=2.5)
    mu = float(np.median(ct))
    sd = float(np.std(ct)) + 1e-6
    feats = np.stack([(ct - mu) / sd, (s1 - mu) / sd, (s2 - mu) / sd, boundary.astype(np.float64)], axis=0)
    return np.clip(feats, -100.0, 100.0).astype(np.float32)


def refine(ct, marks, spacing, boundary, logits, edge):
    delta = np.zeros_like(logits, dtype=np.float32)
    delta[0, marks == 1] = 4.0; delta[1, marks == 1] = -4.0; delta[2, marks == 1] = -4.0
    delta[1, marks == 2] = 4.0; delta[0, marks == 2] = -4.0; delta[2, marks == 2] = -4.0
    delta[2, marks == 3] = 4.0; delta[0, marks == 3] = -4.0; delta[1, marks == 3] = -4.0
    return np.clip(delta, -4.0, 4.0).astype(np.float32)
'''
proto_path.write_text(proto_hdr + proto_body)

guid_path = pathlib.Path("/workspace/guidance.py")
guid_hdr = guid_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
guid_body = '''import numpy as np


def decode(ct, marks, spacing, probabilities):
    pT = probabilities[0].astype(np.float32)
    pO = probabilities[1].astype(np.float32)
    fine = np.clip(0.65 * pT * (1.0 - pO), 0.0, 1.0).astype(np.float32)
    small = tuple(n // 2 for n in ct.shape)
    wide = F.interpolate(
        torch.from_numpy((0.45 * pT * (1.0 - pO)).astype(np.float32))[None, None],
        size=small,
        mode="trilinear",
        align_corners=True,
    )[0, 0].numpy().astype(np.float32)
    return np.clip(fine, 0.0, 1.0), np.clip(wide, 0.0, 1.0)
'''
guid_path.write_text(guid_hdr + guid_body)
PY
