from pathlib import Path
from hashlib import sha256
with open('tests/pins','w') as pins,open('tests/starters','w') as starters:
 for f in sorted([*Path('environment/core').glob('*.py'),Path('environment/student.f32')]):
    data,sep,tail=f.read_bytes().partition(b'# EDIT BELOW\n')
    print(sha256(data).hexdigest(),f.relative_to('environment'),file=pins)
    if sep: print(sha256(tail).hexdigest(),file=starters)
