from pathlib import Path
import glob,json,shutil
a=Path(__file__).resolve().parents[1]
w=a/'a-controls/r0_winner'
for file in ['core/constitutive_models.h','core/mpm_rigid_contact.h','identify.cpp']:
    shutil.copy(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'environment'/file,w/file)
src=next(a.parents[1].glob('synth/harbor-jobs/bme-sol-bme-124*1798581018/*/agent/sessions/**/*.jsonl'))
for l in src.open():
 s=json.loads(l)['payload'].get('input','')
 if "cat > identify.cpp <<'EOF'" in s:
    (w/'identify.cpp').write_text(s.split("<<'EOF'\n")[1].split('\nEOF')[0]+'\n')
 for patch in s.split('*** Update File: ')[1:]:
    name,body=patch.split('\n',1)
    path=w/name
    x=path.read_text()
    for hunk in body.split('*** End Patch')[0].split('@@\n')[1:]:
        old=''.join(k[1:] for k in hunk.splitlines(True) if k[0]!='+')
        new=''.join(k[1:] for k in hunk.splitlines(True) if k[0]!='-')
        assert x.count(old)==1
        x=x.replace(old,new)
    path.write_text(x)
print(src)
