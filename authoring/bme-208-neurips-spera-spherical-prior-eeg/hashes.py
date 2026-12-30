from pathlib import Path
import hashlib,json
D=Path.cwd()
h={}
for f in (D/'environment/eeg').glob('*.py'):
    h[f.name]=hashlib.sha256(f.read_bytes().split(b'    # BEGIN EXTENSION\n')[0]).hexdigest()
(D/'tests/hashes.json').write_text(json.dumps(h,indent=2, sort_keys=True)+'\n')
