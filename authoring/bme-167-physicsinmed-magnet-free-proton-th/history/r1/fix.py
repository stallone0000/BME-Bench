from hashlib import sha256
from pathlib import Path
with open('../tests/fixed.sha256','w') as out:
    for p in sorted(Path('.').rglob('*')):
        if p.is_file() and p.suffix in ('.py','.dat'):
            src = p.read_bytes()
            fixed = src.partition(b'        raise NotImplementedError')[0]
            print(sha256(fixed).hexdigest(),len(fixed) if len(fixed)!=len(src) else 0,p,file=out)
