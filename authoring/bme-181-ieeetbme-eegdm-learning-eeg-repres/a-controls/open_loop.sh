#!/bin/bash
# Match the unconditional joint switching distribution for each episode
# length and label pair. Treat it as independent of the realized trajectory.
set -eu
/solution/solve.sh
python3 - <<'PY'
from pathlib import Path
path = Path("gaussian_diffusion.py")
s = path.read_text()
anchor = "        prob, g, H = _quadrants(center,noise)"
assert s.count(anchor)==1
path.write_text(s.replace(anchor,'''        # Prior cross-covariance with the current h.
        bridge = W[:,0]
        noise = spec["jitter"][a,b]+bridge@_T(bridge)
        for u in range(1,k+1):
            past = bridge@_T(spec["drift"][a,b,u-1])
            noise += W[:,u]@_T(W[:,u])+past@_T(W[:,u])+W[:,u]@_T(past)
            bridge = past+W[:,u]
        prob, g, H = _quadrants(-spec["threshold"][a,b],noise)
        prob = np.broadcast_to(prob,(n,64,4))
        g = np.zeros((n,64,4,2))
        H = np.zeros((n,64,4,2,2))'''))
PY
