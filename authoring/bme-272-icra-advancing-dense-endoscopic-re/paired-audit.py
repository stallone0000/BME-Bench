"""Verify that no evaluation burst was shared across splits."""
import sys
from pathlib import Path
import numpy as np
def seeds(x,draw2):
    out=set()
    for seed in [x,x^817249394686923253] if draw2 else [x]:
        children=np.random.SeedSequence(seed).spawn(13)
        for i,child in enumerate(children):
            if i==12 and seed!=x: continue
            for t in child.spawn(3 if i==12 else (4 if draw2 else 7)):
                v=int(t.generate_state(1)[0])
                assert v not in out
                out.add(v)
    return out
r=Path('runs/r1')
dev=seeds(31012721,True)
fresh=seeds(int((r/'final.seed').read_text()),True)
assert len(dev)==len(fresh)==99 and not dev&fresh
print('Development and fresh each have 96 + 3 unique burst seeds with no overlap.')
cal=dev.copy()
for k in ('fresh','blind','expanded','paired','lock5'):
    x=int((r/(k+'.seed')).read_text())
    cal|=seeds(x,False)
    if k=='expanded':
        cal|=seeds(x ^ 817249394686923253,False)
    if k in ('paired','lock5'):
        cal|=seeds(x,True)
assert not cal&fresh
print('No shared burst seeds with calibration.')
