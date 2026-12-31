from pathlib import Path
from hashlib import sha256
import sys
base=Path(sys.argv[1])
check=base/'tests/check.py'
s=check.read_text().split('LOCK = ')[0]
lock={}
for f,marker in [('pipeline',''),('steering','def calibrate('),('selectivity','def excitability(')]:
    body=(base/'environment'/f'{f}.py').read_bytes()
    prefix=body.split(marker.encode())[0] if marker else body
    lock[f]=(marker,sha256(prefix).hexdigest())
check.write_text(s+'LOCK = '+repr(lock)+'\n'+Path(__file__).with_name('verify.inc').read_text())
