from pathlib import Path
from hashlib import sha256
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
e=t/'environment'
with (t/'tests/fixed.txt').open('w') as f:
    for p in sorted([*e.glob('core/*.py'),e/'driver.py']):
        x,s,_=p.read_bytes().partition(b'# === EXTENSION ===\n')
        print(sha256(x+s).hexdigest(),p.relative_to(e),file=f)
