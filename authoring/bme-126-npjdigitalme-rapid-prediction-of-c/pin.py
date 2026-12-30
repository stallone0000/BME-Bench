from pathlib import Path
import hashlib,sys,re
t=Path(sys.argv[1])
h={k:hashlib.sha256((t/'environment'/f'{k}.py').read_bytes().split(b'# EDIT BELOW\n')[0]).hexdigest() for k in ('integral_transform','predict')}
v=t/'tests/verify.py'
v.write_text(re.sub('^HASHES = .*$',f'HASHES = {h!r}',v.read_text(),flags=re.M))
