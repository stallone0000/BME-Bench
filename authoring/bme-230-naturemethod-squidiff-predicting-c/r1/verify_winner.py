from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
base=a.parents[1]
w=a/'a-controls/r0_winner'
t=base/'easy-pool'/(a.name+'__round-0')/'environment'
trial=base/'synth/harbor-jobs/bme-sol-bme-230-naturemethod-squ-r0-a1-1798631247/bme-230-naturemethod-squidiff-pr__ajnxUrs'
f,=(trial/'agent/sessions').rglob('*.jsonl')
files={k:(t/k).read_text() for k in ('diffusion.py','network.py')}
for k in files: assert files[k]==(base/'tasks'/a.name/'environment'/k).read_text()
for l in f.open():
    r=json.loads(l)['payload']
    s=r.get('input','')
    if 'apply_patch' not in s:continue
    patch=s.split('`')[1]
    assert patch==(w/(r['call_id']+'.patch')).read_text()
    for diff in patch.split('*** Update File: ')[1:]:
        name,*rows=diff.splitlines()
        old='\n'.join(x[1:] for x in rows if x.startswith((' ','-')))
        new='\n'.join(x[1:] for x in rows if x.startswith((' ','+')))
        assert files[name].count(old)==1
        files[name]=files[name].replace(old,new)
for k,v in files.items():
    assert (w/k).read_text()==v
    print(k,'matches archived inputs plus session patches')
