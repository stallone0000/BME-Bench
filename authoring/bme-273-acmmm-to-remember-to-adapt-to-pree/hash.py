from pathlib import Path
import hashlib,re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
h={}
for p in ['utils/util.py','trainer.py']:
 s=(t/'environment'/p).read_text()
 h[p]=hashlib.sha256((s.split('# BEGIN EDIT\n')[0]+s.split('# END EDIT\n')[1]).encode()).hexdigest()
v=t/'tests/verify.py'
v.write_text(re.sub('^HASHES = .*','HASHES = '+repr(h),v.read_text(),flags=re.M))
