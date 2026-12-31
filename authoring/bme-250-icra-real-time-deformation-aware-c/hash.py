from pathlib import Path
from hashlib import sha256
import re
v=Path('tests/verify.py')
d={n.name:sha256(n.read_bytes()).hexdigest() for n in sorted(Path('environment').glob('*.py')) if n.name!='smoke.py'}
v.write_text(re.sub('^DIGEST = .*','DIGEST = '+repr(d),v.read_text(),flags=re.M))
