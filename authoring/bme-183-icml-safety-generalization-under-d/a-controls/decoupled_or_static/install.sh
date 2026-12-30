#!/bin/bash
set -eu
bash /controls/strong_competent_baseline/install.sh
echo 'def estimate(y,u): return [0.]*7' > fit.py
python3 - <<'PY'
p='shield/predictive_shield.py'
s=open(p).read()
s=s[:s.index('        z = self.predictor.plasma')]+'''        # Population correction scale, active insulin credit and pre-meal allowance.
        drift = np.clip(obs[3],-2.,2.)
        meal = 60*obs[12] if obs[13] else 0
        target_b = max(0, (g+15*drift-118)/35 + meal/13 - obs[1])
        target_m = max(0,(88-g-15*drift)/3.5)
        loss = (1.25*b-target_b)**2 + (m-target_m/10)**2
        loss[block] = np.inf
        chosen = loss.argmin()
'''+s[s.index('        mask = torch.zeros_like(base)'):]
open(p,'w').write(s)
PY
