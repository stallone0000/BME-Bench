import sys,hashlib,json
from pathlib import Path
task=Path(sys.argv[1])
env=task/'environment'
files={}
for p in sorted(env.rglob('*.py')):
    if p.name=='smoke.py': continue
    b=p.read_bytes()
    if p.name=='inverse_solver.py': b=b[:b.index(b'    def solve(')]
    files[str(p.relative_to(env))]=None if p.name=='_inverse_utils.py' else hashlib.sha256(b).hexdigest()
(task/'tests/files.json').write_text(json.dumps(files,indent=2)+'\n')
