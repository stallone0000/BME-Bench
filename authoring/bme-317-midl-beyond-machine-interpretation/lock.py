from pathlib import Path
import hashlib
with open('tests/locked','w') as f:
    for path in sorted(Path('environment').glob('*.py')):
        if path.name=='smoke.py': continue
        b=path.read_bytes().split(b'def restore(')[0].split(b'def encode(')[0]
        print(hashlib.sha256(b).hexdigest(),len(b),path.name,file=f)
