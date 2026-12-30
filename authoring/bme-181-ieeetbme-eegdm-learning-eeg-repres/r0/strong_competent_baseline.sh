#!/bin/bash
set -eu
# Switching Gaussian Wiener smoother. Exact colored noise, nuisance, both
# clocks and contact response. Use the time-dependent marginal source
# covariance from the joint state prior, keeping all between-state spread.
/solution/solve.sh
python3 - <<'PY'
from pathlib import Path
f=Path('gaussian_diffusion.py')
s=f.read_text().replace("prior = spec['prior']", """start, trans, group = self.transition(spec)
        marg = []
        for j in range(p):
            marg.append(np.bincount(group//h, weights=start, minlength=n))
            start = trans.T @ start
        prior = np.einsum('pn,nij->pij',np.stack(marg),spec['prior'])
        prior = np.broadcast_to(prior[:,None], (p,n,d,d))""")
s=s.replace('precision[None,:,None]', 'precision[:,:,None]').replace('slogdet(prior)[1][None,:,None]', 'slogdet(prior)[1][:,:,None]')
f.write_text(s)
PY
