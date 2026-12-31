#!/usr/bin/env bash
# Control 5: decoupled-frame-logits (passes all safety/doubly-stochastic/determinism/exam-independence checks, uses raw frame_logits + exact 24-perm normalization + per-frame tag agreement)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

marker = "# Extension boundary\n"
dict_p = Path("/workspace/dictionary.py")
prefix_d = dict_p.read_text().split(marker)[0] + marker
dict_p.write_text(prefix_d + '''    def evidence(self, pixels, tags, frame_logits):
        """Decoupled per-frame header trust from tag vs frame_logits expectation."""
        import numpy as np
        obs = ~np.isnan(tags)
        has_obs = np.any(obs, axis=-1)
        fl = frame_logits.astype(np.float64)
        fl = fl - np.max(fl, axis=-1, keepdims=True)
        probs = np.exp(fl)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        pred_p = np.sum(probs * np.arange(4, dtype=np.float64), axis=-1)
        with np.errstate(invalid="ignore"):
            tag_mean = np.nanmean(tags.astype(np.float64), axis=-1)
        diff = np.where(has_obs, np.abs(tag_mean - pred_p), 0.0)
        trust = 1.0 / (1.0 + np.exp(2.5 * (diff - 0.85)))
        trust = np.where(has_obs, trust, 0.0).astype(np.float64)
        return trust, None
''')

fus_p = Path("/workspace/fusion.py")
prefix_f = fus_p.read_text().split(marker)[0] + marker
fus_p.write_text(prefix_f + '''    def assemble(self, pixels, tags, frame_logits, trust, context):
        """Decoupled per-station exact 24-permutation posterior from raw frame_logits."""
        import itertools
        import numpy as np
        perms = list(itertools.permutations(range(4)))
        pm = np.zeros((24, 4, 4), dtype=np.float64)
        for i, perm in enumerate(perms):
            for p in range(4):
                pm[i, p, perm[p]] = 1.0
        ll_pc = np.transpose(frame_logits.astype(np.float64), (0, 1, 3, 2))
        scores = np.einsum("bspc,kpc->bsk", ll_pc, pm)
        scores -= np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= np.sum(w, axis=-1, keepdims=True)
        return np.einsum("bsk,kpc->bspc", w, pm).astype(np.float64)
''')
PY
echo "Control 5 (decoupled-frame-logits-exact) applied"
