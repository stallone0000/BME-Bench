from pathlib import Path
import hashlib,re
root=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).parent.name
p=root/'tests/verify.py'
h={n:hashlib.sha256((root/'environment'/n).read_bytes()).hexdigest() for n in ['pose_utils.py','operators.py','session.py']}
p.write_text(re.sub('^FIXED = .*','FIXED = '+repr(h),p.read_text(),flags=re.M))
