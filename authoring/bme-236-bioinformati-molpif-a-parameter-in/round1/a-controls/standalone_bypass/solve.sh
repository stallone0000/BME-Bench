#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace/core/models
cat > standalone.py <<'PY'
import numpy as np
from .exact import posterior
from .reduce import compress

def solve(c):
    m,b,p,tr,ok=posterior(c)
    contacts=np.exp(-.5*(np.linalg.norm(c['xyz'][:,:,None]-c['pocket'],axis=-1)-3.5)**2)
    h,l=compress(c,contacts,m,b,p,tr,ok)
    return dict(mass=m,bonds=b,poses=h,labels=l)
PY
python3 - <<'PYCODE'
from pathlib import Path
p=Path("model.py")
s=p.read_text()
p.write_text(s[:s.index("    def reconstruct")] + """    def reconstruct(self,case):
        from .standalone import solve
        return solve(case)

""" + s[s.index("    def interdependency_modeling"):])
PYCODE
