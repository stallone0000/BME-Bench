"""Synchronize published and independently scored ceilings from a calibration decision."""
import re,sys
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pool,cap=[list(map(float,s.split(','))) for s in sys.argv[1:]]
assert len(pool)==len(cap)==4
for base in [t/'tests',a/'runs/repair/fresh',a/'runs/repair/holdout',a/'runs/repair/unseen']:
    p=base/'audit.py'
    s=p.read_text()
    for tag,values in [('pool',pool),('cap',cap)]:
        s=re.sub('^'+tag+'=np.array.*$',tag+'=np.array('+str(values)+')',s,flags=re.M)
    p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text()
for label,x,y in zip(['Forecast','Mortality','Calibration','Domain'],pool,cap):
    s=re.sub(r'^\| '+label+r' \| .*$',f'| {label} | {x} | {y} |',s,flags=re.M)
p.write_text(s)
