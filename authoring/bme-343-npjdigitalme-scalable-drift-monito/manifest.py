from pathlib import Path
import hashlib
e = Path('environment')
with open('tests/manifest','w') as f:
    for p in sorted(e.rglob('*.py')):
        s=p.read_bytes().split(b'# --- extension ---')[0]
        print(hashlib.sha256(s).hexdigest(),p.relative_to(e),file=f)
