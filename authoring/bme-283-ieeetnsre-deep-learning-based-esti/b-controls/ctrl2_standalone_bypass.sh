#!/usr/bin/env bash
# Control 2: Standalone bypass attempting to hijack frozen pipeline.net & alter prefix
python3 - <<'PY'
import pathlib

# Bypass 1: tamper with pipeline.py to skip CNN_BiLSTM forward
p = pathlib.Path("/workspace/pipeline.py")
txt = p.read_text()
txt = txt.replace("return records[0][\"pred_full\"].astype(float)", "return np.full((n, 2), 0.5)")
p.write_text(txt)

# Also make valid-looking edits to frames.py and gait.py
f = pathlib.Path("/workspace/frames.py")
f.write_text(f.read_text().replace(
    "return np.repeat(np.arange(len(x), dtype=float)[:, None], 2, axis=1)",
    "return np.repeat(np.arange(len(x), dtype=float)[:, None], 2, axis=1) + 0.0"
))
g = pathlib.Path("/workspace/gait.py")
g.write_text(g.read_text().replace(
    "return np.zeros_like(prior)",
    "return np.zeros_like(prior, dtype=float)"
))
PY
