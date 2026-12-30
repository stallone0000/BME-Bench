"""Check the frozen upstream bytes and record the exact Round 2 task inputs."""
from pathlib import Path
import re, hashlib, subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
test=(t/'tests/grade.py').read_text()
for name,key in [('channels','CHANNELS'),('window','WINDOW'),('spatial','SPATIAL_PREFIX')]:
    data=(t/'environment'/(name+'.py')).read_bytes()
    if name=='spatial':
        prefix,marker,_=data.partition(b'    # Extension point\n')
        assert marker
        data=prefix+marker
    assert hashlib.sha256(data).hexdigest()==re.search('^EXPECTED_'+key+'_SHA256 = "(.+)"$',test,re.M)[1]
subprocess.run(['python3',str(a/'public.py')],check=True)
files=[str(p.relative_to(t)) for d in ('environment','tests','solution') for p in sorted((t/d).iterdir())]
raw=subprocess.check_output(['sha256sum',*files,'task.toml','instruction.md'],cwd=t)
(a/'frozen.sha256').write_bytes(raw)
