#!/bin/bash
set -eu
cd /controls
# Replace sum-product with max-product and store a deterministic maximizing
# history for each separator assignment. Backtracking gives one joint call.
python3 - <<'PY'
from pathlib import Path
s=Path('strong_competent_baseline/ve.inc').read_text()
i=s.index('        if(!isfinite(logZ))')
j=s.index('\n    }',i)
s=s[:i]+'''        if(branch.logZ>logZ) *this=move(branch);'''+s[j:]
i=s.index('            for(int j=0;j<d[x];j++) sum+=')
j=s.index('\n        }',i)
s=s[:i]+'''            int chosen=max_element(a,a+d[x])-a;
            fill(a,a+d[x],0.);
            a[chosen]=1;
            message.push_back(peak);'''+s[j:]
Path('/workspace/genome.cpp').write_text(s+Path('map_order/mode.inc').read_text())
PY
