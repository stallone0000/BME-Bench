"""Rebuild final files from nl -ba output then replay the two remaining edit scripts."""
import json, sys, re, subprocess
from pathlib import Path
entries=[json.loads(s)['payload'] for s in Path(sys.argv[1]).read_text().splitlines()]
out=json.loads(entries[329]['output'][1]['text'])['output']
files=[]
for line in out.splitlines():
    if line.startswith('total '): break
    num,txt=line.split('\t',1)
    if int(num)==1: files.append([])
    assert int(num)==len(files[-1])+1
    files[-1].append(txt+'\n')
for lines,name,size in zip(files,['sampling.py','SAKE.py'],[16179,4797], strict=True):
    Path(name).write_text(''.join(lines)); assert Path(name).stat().st_size==size
for i in [344,361]:
    cmd=entries[i]['input']
    script=cmd.split("python3 - <<'PY'\n",1)[1].split('\nPY\n',1)[0].replace('\\\\','\\')
    subprocess.run([sys.executable,'-c',script],check=True)
