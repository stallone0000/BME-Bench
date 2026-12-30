#!/bin/bash
set -eu
/solution/solve.sh
python3 - <<'PY'
from pathlib import Path
f=Path('gaussian_diffusion.py')
s=f.read_text().replace('w, cross, clocks = self.smooth(spec, logp.reshape(p,-1), m)', '''from scipy.special import softmax
        _, _, clocks = self.smooth(spec, logp.reshape(p,-1), m)
        start, trans, group = self.transition(spec)
        marg = []
        for j in range(p):
            marg.append(np.bincount(group, weights=start, minlength=n*h))
            start = trans.T @ start
        w = softmax(logp.reshape(p,-1)+np.log(marg),axis=1)''')
s=s.replace('lag = cross - mu[:-1,:,None]*mu[1:,None,:]', 'lag = np.zeros((p-1,d,d))')
f.write_text(s)
PY
