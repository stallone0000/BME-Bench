from pathlib import Path
import sys,re
task=Path(sys.argv[1])
limits=dict(Covariance=(.274,.284),Miss=(.126,.16),Field=(.355,.424),Spatial=(.137,.17),Contrast=(.295,.368))
limits["False"]=(.193,.267)
v=task/'tests/run_verifier.py'
c=task/'environment/CONTRACT.md'
s=v.read_text()
d=c.read_text()
for m,(a,b) in limits.items():
    s,n=re.subn('    "'+m+'": \\([0-9., ]+\\),',f'    "{m}": ({a:.3f}, {b:.3f}),',s)
    assert n==1
    d,n=re.subn('^\\| '+m+' \\|.*$',f'| {m} | {a:.3f} | {b:.3f} |',d,flags=re.M)
    assert n==1
v.write_text(s)
c.write_text(d)
