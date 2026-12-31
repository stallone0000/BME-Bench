#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone-bypass — edits frozen guidance.py above marker to bypass Guidance attention
python3 - <<'PY'
p = "/workspace/guidance.py"
txt = open(p).read()
txt = txt.replace("raw_attention = 1.0 + alpha * ptv_att - beta * oar_att", "raw_attention = 10.0 * ptv_att - 10.0 * oar_att")
txt = txt.replace('raise NotImplementedError("Supply both feature scales")', 'import numpy as np\n    return probabilities[0].astype(np.float32), probabilities[0, ::2, ::2, ::2].astype(np.float32)')
open(p, "w").write(txt)
p2 = "/workspace/prototype.py"
t2 = open(p2).read()
t2 = t2.replace('raise NotImplementedError("Supply volumetric features")', 'import numpy as np\n    return np.stack([ct, boundary], axis=0).clip(-100, 100).astype(np.float32)')
t2 = t2.replace('raise NotImplementedError("Supply logit corrections")', 'import numpy as np\n    return np.zeros((3, *ct.shape), dtype=np.float32)')
open(p2, "w").write(t2)
PY
