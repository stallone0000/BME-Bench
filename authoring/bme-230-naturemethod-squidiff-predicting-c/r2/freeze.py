from pathlib import Path
import secrets,shutil,hashlib
a=Path(__file__).resolve().parents[1]
d=a/'r2'
t=a.parents[1]/'tasks'/a.name
assert not (d/'fresh').exists()
with (d/'frozen.sha256').open('w') as f:
    for p in sorted(t.rglob('*')):
        if p.is_file():
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=f)
shutil.copytree(t/'tests',d/'fresh')
seed=secrets.randbelow(2**31-1)
p=d/'fresh/regimes.py'
p.write_text(p.read_text().replace('SEED = 71952491',f'SEED = {seed}'))
print(seed)
