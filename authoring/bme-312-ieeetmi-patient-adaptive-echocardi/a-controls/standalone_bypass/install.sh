set -e
cp /private/a-controls/standalone_bypass/reconstruct.py .
python3 - <<'PY'
import numpy as np
from reconstruct import reconstruct
x = np.arange(4,96,8)
y = np.random.default_rng(1).uniform(size=(96,96))
out = reconstruct(y,x)
assert np.allclose(out[:,x],y[:,x]) and np.isfinite(out).all()
print('Detached reconstruction OK')
PY
