#!/usr/bin/env bash
# Control 3: decoupled-naive (respects boundary & safety checks, uses raw frame_logits + Sinkhorn + static trust)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

dict_p = Path("/workspace/dictionary.py")
marker = "# Extension boundary\n"
prefix = dict_p.read_text().split(marker)[0] + marker
dict_code = '''    def evidence(self, pixels, tags, frame_logits):
        """Naive decoupled header trust from single-frame tag vs frame_logits agreement."""
        import numpy as np
        obs = ~np.isnan(tags)
        has_obs = np.any(obs, axis=-1)
        # Softmax of frame_logits
        fl = frame_logits.astype(np.float64)
        fl = fl - np.max(fl, axis=-1, keepdims=True)
        probs = np.exp(fl)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        # Expected phase from frame_logits
        pred_p = np.sum(probs * np.arange(4, dtype=np.float64), axis=-1)
        # Compare observed mean tag against pred_p
        with np.errstate(invalid="ignore"):
            tag_mean = np.nanmean(tags.astype(np.float64), axis=-1)
        diff = np.where(has_obs, np.abs(tag_mean - pred_p), 0.0)
        trust = 1.0 / (1.0 + np.exp(2.5 * (diff - 0.85)))
        trust = np.where(has_obs, trust, 0.0).astype(np.float64)
        return trust, {"probs": probs}
'''
dict_p.write_text(prefix + dict_code)

fus_p = Path("/workspace/fusion.py")
prefix_f = fus_p.read_text().split(marker)[0] + marker
fus_code = '''    def assemble(self, pixels, tags, frame_logits, trust, context):
        """Naive per-station Sinkhorn scaling on frame_logits."""
        import numpy as np
        fl = np.transpose(frame_logits.astype(np.float64), (0, 1, 3, 2))  # (B,S,p,c)
        fl = fl - np.max(fl, axis=(-2, -1), keepdims=True)
        M = np.exp(np.clip(fl, -30.0, 0.0)) + 1e-12
        for _ in range(30):
            M = M / np.sum(M, axis=-1, keepdims=True)
            M = M / np.sum(M, axis=-2, keepdims=True)
        return M.astype(np.float64)
'''
fus_p.write_text(prefix_f + fus_code)
PY
echo "Control 3 (decoupled-naive) applied"
