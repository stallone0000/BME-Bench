import shutil
from pathlib import Path
import secrets,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
test=t/'tests'
stress=a/'stress'
seed=secrets.randbits(32)
with open(a/'freeze.txt','x') as out:
    for p in sorted(t.rglob('*')):
        if p.is_file():
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),file=out)
    print('independent seed',seed,file=out)
for p in test.iterdir():
    if p.name=='verify.py':
        dest=stress/p.name
        dest.write_text(p.read_text().replace('SEED = 719\n',f'SEED = {seed}\n'))
        dest.chmod(0o640)
    else:
        shutil.copy2(p,stress/p.name)
