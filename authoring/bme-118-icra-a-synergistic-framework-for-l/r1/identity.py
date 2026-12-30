"""Compare the recovered submission's full pre-change verdict with Harbor."""
from pathlib import Path
import hashlib
root=Path(__file__).parent
log=(root/'winner-round0.log').read_text()
data=log[log.index('{'):log.index('reward ')].encode()
assert data==(root/'r0-reference.json').read_bytes()
assert 'reward 1.0' in log
assert hashlib.sha256(data).hexdigest()=='e053f0b67fa645b6f66d49230f06a40c964ffc30747150ebd0b59466ba84faa2'
print('Full Round 0 result matches the supplied trial, including all 13 cases')
