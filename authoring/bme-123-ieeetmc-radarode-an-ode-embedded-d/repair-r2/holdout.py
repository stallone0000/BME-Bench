from hashlib import sha256
from pathlib import Path
import shutil
D=Path(__file__).resolve().parent
T=D.parents[2]/'tasks'/D.parent.name
digest=sha256((D/'before-worker-fix.sha256').read_bytes()).digest()
for i in range(3):
    seed=int.from_bytes(digest[4*i:4*i+4],'big')
    print(i,seed)
    path=D/f'holdout{i}-tests'
    shutil.copytree(T/'tests',path)
    v=path/'verify_blind.py'
    v.write_text(v.read_text().replace('BASE_SEED = 719483621',f'BASE_SEED = {seed}'))
