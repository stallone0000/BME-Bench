from pathlib import Path
import re
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
f=d/'tests/grader.py'
g=f.read_text()
p=d/'environment/CONTRACT.md'
s=p.read_text()
bounds=[
    ('link_err','Link error',.102,.159),
    ('frame_err','Frame error',.394,.498),
    ('sparse_state','Sparse state',.734,.815),
    ('heldout_rms','Held-out expression RMS',1.405,1.680),
    ('b_miss','Boundary miss',.168,.194),
    ('f_bound','False boundary',.251,.287),
]
for key,title,x,y in bounds:
 g=re.sub('^    "'+key+'": .*',f'    "{key}": {{"pool": {x:.3f}, "max_regime": {y:.3f}}},',g,flags=re.M)
 s=re.sub('^\\| '+title+' .*',f'| {title} | {x:.3f} | {y:.3f} |',s,flags=re.M)
f.write_text(g)
p.write_text(s)
