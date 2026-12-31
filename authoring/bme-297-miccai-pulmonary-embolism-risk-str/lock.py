import hashlib
from pathlib import Path
task=Path(__file__).resolve().parents[2]/"tasks"/Path(__file__).resolve().parent.name
locks={}
def sha(x):
    return hashlib.sha256(x).hexdigest()
for name in ['pipeline.py','scores.py','vn_g.py']:
    prefix,mark,impl=(task/'environment'/name).read_bytes().partition(b'# EXTEND BELOW\n')
    locks[name]=(sha(prefix+mark),sha(impl.strip()) if mark else '')
p=task/'tests/grade.py'
p.write_text(''.join('LOCKS = '+repr(locks)+'\n' if x.startswith('LOCKS = ') else x for x in p.read_text().splitlines(True)))
