from pathlib import Path
import hashlib
with open('../tests/sources','w') as f:
    for path in sorted(Path('.').rglob('*.py')):
        raw = path.read_bytes().partition(b'# Extension point\n')[0]
        print(hashlib.sha256(raw).hexdigest(),path,file=f)
