"""Set the two copies of each proposed ceiling together, prior to holdout."""
from pathlib import Path
import re,sys
author = Path(__file__).resolve().parents[1]
root = author.parents[1]/'tasks'/author.name
p = root/'tests/grade.py'
s = p.read_text()
c = root/'environment/CONTRACT.md'
doc = c.read_text()
pool,maxima = [row.split(',') for row in sys.argv[1:]]
assert len(pool)==len(maxima)==6
for key,row in [('pooled',pool),('regional',maxima)]:
    s = re.sub(rf'^{key} = .*',f"{key} = np.array([{','.join(row)}])",s,flags=re.M)
for name,u,v in zip(('Attenuation','Temporal','Section','Drift','Stripe','Projection'),pool,maxima):
    assert 0<float(u)<float(v)
    doc,n=re.subn(rf'^(\| {name} \| [^|]+\| ).*',rf'\g<1>{u} | {v} |',doc,flags=re.M)
    assert n==1
p.write_text(s)
c.write_text(doc)
