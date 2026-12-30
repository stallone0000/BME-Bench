#!/bin/bash
set -eu
# A functional replacement driver using the standalone population scorer
# for certificates. Leaves all predicted panels and metrics available.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('pipeline.py')
s=p.read_text()
a=s.index('        z=torch.tensor')
b=s.index('    return theta,result',a)
s=s[:a]+'''        z=v_optimizer.np.array([v for v,w in rows])
        x,g,o=v_optimizer.features((A,G,L),O,z,True)
        result.append([rows,v_optimizer.np.column_stack((x,g,o)).tolist()])
'''+s[b:]
p.write_text(s)
PY
python3 smoke.py
