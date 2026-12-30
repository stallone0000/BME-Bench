"""Replay the successful workspace writes from the archived agent rollout."""
from pathlib import Path
import json,sys,re,shutil
root=Path(__file__).resolve().parent
for f in ['ffd.py','gaussian/render_query.py']:
    p=root/'cbct4d'/f
    p.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(Path(sys.argv[1])/'environment/cbct4d'/f,p)
for row in open(sys.argv[2]):
    call=json.loads(row)['payload']
    if call.get('name')!='exec': continue
    code=call.get('input','')
    m=re.search(r"cmd:`cat > (cbct4d/\S+?) <<'PY'\n(.*?)\nPY",code,re.S)
    if m:
        print(m[1],len(m[2]))
        (root/m[1]).write_text(m[2]+'\n')
    for step in code.split('*** Begin Patch\n')[1:]:
        patch=step.split('*** End Patch')[0]
        assert '\\' not in patch
        for section in patch.split('*** Update File: ')[1:]:
            name,body=section.split('\n',1)
            print(name,len(body))
            p=root/name
            src=p.read_text().splitlines()
            pos=0
            for chunk in re.split(r'^@@[^\n]*\n',body,flags=re.M)[1:]:
                lines=chunk.splitlines()
                old=[s[1:] for s in lines if not s.startswith('+')]
                new=[s[1:] for s in lines if not s.startswith('-')]
                places=[i for i in range(pos,len(src)) if src[i:i+len(old)]==old]
                if not places: raise ValueError((chunk,pos))
                i=places[0]
                src[i:i+len(old)]=new
                pos=i+len(new)
            p.write_text('\n'.join(src)+'\n')
