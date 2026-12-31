from pathlib import Path
import hashlib
d=Path('environment')
s=(d/'networks.py').read_bytes()
p=s[:s.index(b'    def refine')]
sha=lambda b: hashlib.sha256(b).hexdigest()
with open('tests/locked.py','w') as out:
    print('frozen =', {f:sha((d/f).read_bytes()) for f in ('backbone.py','layers.py','parameters.f32')},file=out)
    print('length, digest, starter =',len(p),',',repr(sha(p)),',',repr(sha(s)),file=out)
