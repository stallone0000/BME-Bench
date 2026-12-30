"""Freeze the published limits and draw a new independent validation bank."""
from pathlib import Path
import hashlib, re, secrets, shutil, json, sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/grade.py'
s=p.read_text()
contract=t/'environment/CONTRACT.md'
doc=contract.read_text()
units=(1,1.75,1,1.35)
pool=[round(float(sys.argv[1])*u,5) for u in units]
single=[round(float(sys.argv[2])*u,5) for u in units]
for k,v in [('pool',pool),('single',single)]:
    s=re.sub('^'+k+' = .*',k+' = np.array('+repr(v)+')',s,flags=re.M)
for name,x,y in zip(['Forecast','Mortality','Calibration','Domain'],pool,single):
    doc=re.sub(r'^\| '+name+r' \| .*',f'| {name} | {x} | {y} |',doc,flags=re.M)
p.write_text(s)
contract.write_text(doc)
root=a/'validation'
for f in p.parent.iterdir():
    shutil.copy2(f,root/f.name)
seed=1000000+secrets.randbelow(10**9)
v=root/'bank.py'
v.write_text(v.read_text().replace('SEED_OFFSET = 0','SEED_OFFSET = '+str(seed)))
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
files={str(f.relative_to(t)):sha(f) for f in sorted(t.rglob('*')) if f.is_file()}
data=dict(seed_offset=seed,limits=dict(pool=pool,single=single),files=files,bank=sha(v))
(a/'runs/r1/freeze.json').write_text(json.dumps(data,indent=2)+'\n')
print(seed,pool,single)
