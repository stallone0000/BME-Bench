from pathlib import Path
import hashlib,json
def sha(data):
    return hashlib.sha256(data).hexdigest()
m={}
for name in ['frames.py','gait.py','encoder.py','pipeline.py','source.npy']:
    data=Path(name).read_bytes()
    m[name]=sha(data)
    if name in ['frames.py','gait.py']:
        fixed,rest=data.split(b'def synchronize(' if name=='frames.py' else b'def reconstruct(',1)
        m[name]={'fixed':sha(fixed),'starter':sha(rest)}
Path('../tests/manifest.json').write_text(json.dumps(m,indent=2)+'\n')
