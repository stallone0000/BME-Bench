import hashlib
from pathlib import Path
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
mark=b'// EXTENSION POINT\n'
def sha(b): return hashlib.sha256(b).hexdigest()
with (t/'tests/sources').open('w') as f:
    for p in sorted((t/'environment').iterdir()):
        if p.suffix not in ('.c','.cpp','.h','.hpp'): continue
        data=p.read_bytes()
        if mark in data: print(p.name,sha(data[:data.index(mark)+len(mark)]),sha(data),file=f)
        else: print(p.name,sha(data),file=f)
