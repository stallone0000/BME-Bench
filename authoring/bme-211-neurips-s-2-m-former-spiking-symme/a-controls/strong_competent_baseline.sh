#!/bin/bash
# Two-stage receiver. Estimate the two reference templates from the entire
# recording by common-mode clustering and a contact-weighted calibration
# pass. Reclassify the path per packet during source recovery, retaining the
# fitted templates. Still refine sensitivity, contact, timings and gains.
set -eu
/solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('circuit.py')
s=p.read_text()
a=s.index('            norms += 50.')
b=s.index('            u = loading()',a)
s=s[:a]+'''            if it == 0:
                table += rhs/(norms+50.)
                table = np.clip(table/table.mean(-1,keepdims=True),.05,2.)
            elif it >= 2:
                beta += (num+60.*(.9-beta))/(den+60.)
                beta = np.clip(beta,.6,1.2)
'''+s[b:]
p.write_text(s)
PY
