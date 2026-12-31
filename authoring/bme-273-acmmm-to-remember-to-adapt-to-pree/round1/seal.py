"""Freeze the task before drawing the independent validation and probe seeds."""
from pathlib import Path
from hashlib import sha256
from secrets import randbits
import json, re
here = Path(__file__).resolve().parent
a = here.parent
task = a.parents[1]/'tasks'/a.name
manifest = {str(p.relative_to(task)):sha256(p.read_bytes()).hexdigest()
            for p in sorted(task.rglob('*')) if p.is_file()}
f = here/'freeze.json'
if not f.exists():
    f.write_text(json.dumps(manifest,indent=2)+'\n')
assert json.loads(f.read_text()) == manifest
dest = a/'repair/r1-sealed'
dest.mkdir(exist_ok=True)
seed = here/'seed'
if not seed.exists():
    seed.write_text(f'{randbits(60)} {randbits(60)}\n')
main, probe = seed.read_text().split()
for p in (task/'tests').iterdir():
    content = p.read_text()
    if p.name == 'phantom.py':
        for old,new in [('54397832',main),('12248621',probe)]:
            assert content.count('base_seed='+old)==1
            content=content.replace('base_seed='+old,'base_seed='+new)
    copy=dest/p.name
    if not copy.exists():
        copy.write_text(content)
        copy.chmod(p.stat().st_mode)
    assert copy.read_text()==content
print('Verified task hashes and sealed seed-only copy.')
