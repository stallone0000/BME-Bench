from pathlib import Path
import hashlib,re
def sha(data):
    return hashlib.sha256(data).hexdigest()
hashes = {}
for name in ('panel.py','inheritance.py','consistency.py'):
    data = Path('environment',name).read_bytes()
    prefix = data.split(b'# EDIT BELOW\n',1)[0]
    hashes[name] = [sha(prefix),sha(data) if prefix!=data else None]
p=Path('tests/grade.py')
p.write_text(re.sub('^HASHES = .*','HASHES = '+repr(hashes),p.read_text(),flags=re.M))
