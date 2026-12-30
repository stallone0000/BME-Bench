from pathlib import Path
import json,shutil,re,hashlib
a=Path(__file__).resolve().parent
root=a.parents[1]
w=a/'a-controls/r0_winner'
w.mkdir(exist_ok=True)
for name in ('DataPath.py','run_parameter_images.py'):
    shutil.copyfile(root/'easy-pool'/f'{a.name}__round-0/environment'/name,w/name)
f,=(root/'synth/harbor-jobs/bme-sol-bme-194-scienceadvan-ai--r0-a1-1798618914').rglob('rollout-*.jsonl')
for i,l in enumerate(f.open()):
    if i not in (63,73,144,182,203,254): continue
    src=json.loads(l)['payload']['input']
    if '*** Begin Patch' in src:
        patch=src.split('*** Begin Patch\n')[1].split('*** End Patch')[0]
        for part in patch.split('*** Update File: ')[1:]:
            name,*hunks=part.split('\n@@\n')
            path=w/name
            lines=path.read_text().splitlines()
            pos=0
            for hunk in hunks:
                old=[s[1:] for s in hunk.splitlines() if s.startswith((' ','-'))]
                new=[s[1:] for s in hunk.splitlines() if s.startswith((' ','+'))]
                start=next(j for j in range(pos,len(lines)) if lines[j:j+len(old)]==old)
                lines[start:start+len(old)]=new
                pos=start+len(new)
            path.write_text('\n'.join(lines)+'\n')
    if i in (63,73):
        with (w/'reconstruction.py').open('w' if i==63 else 'a') as out:
            out.write(src.split("reconstruction.py <<'PY'\n")[1].split('\nPY')[0]+'\n')
for path in sorted(w.glob('*.py')):
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)
