from pathlib import Path
import numpy as np
from panels import PANEL_SPECS
from validation import PANEL_SPECS as fresh
from verify import EDGE_SPECS
import json,hashlib
contract=Path('/workspace/CONTRACT.md').read_text()
rows=[[float(x.strip()) for x in row.split('|')[3:-1]] for row in contract.splitlines() if row.startswith(('| (','| Pooled'))]
assert rows==json.loads(Path('/private/r2/limits.json').read_text())
assert len(fresh)==len(PANEL_SPECS)==4
seen=set()
def history(ns,rank,ep):
    a,b=ns
    assert 4<=min(ns)<=max(ns)<=10 and 8<=rank<=min(18,np.floor(.36*((a+1)*(b+1)-2)))
    assert 1<=len(ep)<=5 and ep.shape[1]==9
    assert 50<=ep[:,0].min()<=ep[:,0].max()<=1100 and ep[:,0].sum()<=3000
    assert 800<=ep[:,1:5].min()<=ep[:,1:5].max()<=20000
    assert 1e-6<=ep[:,5:].min()<=ep[:,5:].max()<=6e-4
    digest=hashlib.sha256(ep.tobytes()).hexdigest()
    assert digest not in seen
    seen.add(digest)
for suite in [PANEL_SPECS,fresh]:
    for j,(_,ns,rank,cap,cases) in enumerate(suite):
        assert len(cases)==3 and cap==rows[j]
        for label,k,seed,ep in cases:
            assert 1<=k<=12
            history(ns,rank,ep)
for _,ns,r,k,seed,ep in EDGE_SPECS:
    history(ns,r,ep)
print('24 distinct scored histories and 4 edge schedules within domain. Public limits match.')
