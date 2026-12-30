import hashlib,json,shutil,os,subprocess
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
w=a/'a-controls/r1_winner'
w.mkdir(exist_ok=True)
for name in ('DataPath.py','run_parameter_images.py'):
    shutil.copyfile(root/'easy-pool'/f'{a.name}__round-1/environment'/name,w/name)
f,=(root/'synth/harbor-jobs/bme-sol-bme-194-scienceadvan-ai--r1-a1-1798623239').rglob('rollout-*.jsonl')
for i,l in enumerate(f.open()):
    if i not in (50,93,125,147,180,232): continue
    src=json.loads(l)['payload']['input'].split('cmd:`')[1].split('`,yield')[0]
    src=src.replace(chr(92)+'\n','').replace(chr(92)*2,chr(92))
    patch=src.split("python3 - <<'PY'\n")[1].split('\nPY\n')[0]
    subprocess.run(['python3','-c',patch],cwd=w,check=True)
    if i==50:
        (w/'reconstruction.py').write_text(src.split("reconstruction.py <<'PY'\n")[1].split('\nPY')[0]+'\n')
(w/'solve.sh').write_text('#!/bin/bash\nset -eu\ncp /solution/*.py /workspace/\n')
for path in sorted(w.glob('*.py')):
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)
