"""Replay both sets of independent per-regime outputs against shipping limits."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'/tests')
import grade
root = Path(__file__).resolve().parent
assert np.allclose(grade.POOL,[.00625,.01160,.00198,.00131,.01125])
assert np.allclose(grade.LIMIT,[.00785,.0141,.00255,.00193,.01425])
for name in ['dev1','dev2','stress1','stress2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    lines=(root/('final-'+name+'.log')).read_text().splitlines()
    rows=np.array([list(map(float,l.split()[2:])) for l in lines if l.startswith('family ')])
    if not len(rows):
        assert name in ('nop','standalone_bypass') and 'reward 0.0' in lines
        print(name,'invalid, 0.0')
        continue
    assert rows.shape==(12,5)
    costs=rows.copy()
    costs[:,2]=(2*rows[:,2]+rows[:,3])/3
    costs[:,3]=(rows[:,2]+2*rows[:,3])/3
    observed=np.r_[rows.mean(0),costs.max(0)]
    limits=np.r_[grade.POOL,grade.LIMIT]
    # Printed family scores are rounded to ten decimal places.
    assert np.min(abs(observed-limits))>1e-9
    win=(observed<=limits).all()
    assert ('reward '+str(float(win))) in lines
    if name.startswith(('dev','stress')):
        assert win
        margin=100*(1-observed/limits)
        assert np.min(margin)>=15 and np.max(margin)<=24
        print(name, '1.0, margins',margin.round(3))
    else:
        assert not win
        print(name,'0.0, violations per regime',(costs>grade.LIMIT).sum(1))
