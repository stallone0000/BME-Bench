from pathlib import Path
import hashlib, sys
root=Path(sys.argv[1])
pins={}
for name in ('source.json','model.py','dataset.py','utils.py'):
    data=(root/'environment'/name).read_bytes()
    if name in ('model.py','dataset.py'):
        data=data[:data.index(b'    # EDIT BELOW\n')+len(b'    # EDIT BELOW\n')]
    pins[name]=hashlib.sha256(data).hexdigest()
p=root/'tests/verify.py'
p.write_text(''.join('FROZEN = '+repr(pins)+'\n' if l.startswith('FROZEN = ') else l for l in p.read_text().splitlines(True)))
