"""Derive stricter limits using the two retired sets exclusively."""
from pathlib import Path
import json,math,hashlib,re,shutil
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
old=a/'calibration/r1/pre-cap'
root=a/'runs/r1'
cfg=json.loads((old/'r1/freeze.json').read_text())
names=['forecast','mortality','calibration','domain']
def extrema(seed):
    log=a/f'calibration/r1/first-cap/recheck-{seed}/results.json'
    r=json.loads(log.read_text())
    return [r['pooled'][k] for k in names]+[max(c['errors'][k] for c in r['cases']) for k in names]
previous=cfg['limits']['pool']+cfg['limits']['single']
# Leave one tenth of a percentage point in reserve below 28%.
limits=[min(x,math.floor(1e4*min(y,z)/.721)/1e4) for x,y,z in zip(previous,extrema(988751687),extrema(325342885))]
pool,single=limits[:4],limits[4:]
print(previous,limits)
p=t/'tests/grade.py'
s=(old/'tests/grade.py').read_text()
contract=t/'environment/CONTRACT.md'
doc=(old/'CONTRACT.md').read_text()
for k,v in [('pool',pool),('single',single)]:
    s=re.sub('^'+k+' = .*',k+' = np.array('+repr(v)+')',s,flags=re.M)
for name,x,y in zip(names,pool,single):
    doc=re.sub(r'^\| '+name.capitalize()+r' \| .*',f'| {name.capitalize()} | {x} | {y} |',doc,flags=re.M)
p.write_text(s)
contract.write_text(doc)
shutil.copy2(p,a/'validation/grade.py')
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
files={str(f.relative_to(t)):sha(f) for f in sorted(t.rglob('*')) if f.is_file()}
assert {k for k in files if cfg['files'][k]!=files[k]}=={'tests/grade.py','environment/CONTRACT.md','solution/sampler.py'}
assert cfg['bank']==sha(a/'validation/bank.py')
cfg.update(limits=dict(pool=pool,single=single),files=files)
(root/'freeze.json').write_text(json.dumps(cfg,indent=2)+'\n')
for seed in (988751687,325342885):
    h=[100*(1-x/y) for x,y in zip(extrema(seed),limits)]
    print(seed,h)
    assert max(h)<28
