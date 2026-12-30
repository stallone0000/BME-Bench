from pathlib import Path
import re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
limits=[
("Tracking", .0322,.01885),
("Intrinsic shape",.00287,.00170),
("Volume ratio",.00161,.00099),
("Reconstruction",.001195,.00070),
("Velocity",.247,.1495)]
p=t/'environment/CONTRACT.md'
s=p.read_text()
for i,(field,m,w) in enumerate(limits):
 s=re.sub(r'^(\| '+field+r'[^|]*\|[^|]*\|).*$',rf'\g<1> {m} | {w} |',s,flags=re.M)
p.write_text(s)
p=t/'tests/grader.py'
s=p.read_text()
for j,axis in enumerate(['MEAN','WORST'],1):
 s=re.sub('^'+axis+'_CEILINGS = .*$',axis+'_CEILINGS = np.array('+str([x[j] for x in limits])+')',s,flags=re.M)
p.write_text(s)
