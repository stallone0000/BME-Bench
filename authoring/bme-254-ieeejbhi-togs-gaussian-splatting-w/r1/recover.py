"""Verify archived winning workspace against replay of the recorded file edits."""
from pathlib import Path
import hashlib, json, re, shutil, subprocess, tempfile
base=Path(__file__).resolve().parents[1]
root=base.parents[1]
job=root/'synth/harbor-jobs/bme-sol-bme-254-ieeejbhi-togs-ga-r0-a1-1798699081/bme-254-ieeejbhi-togs-gaussian-s__FcU6y9a'
assert float((job/'verifier/reward.txt').read_text())==1.
rollout,=(job/'agent/sessions').rglob('*.jsonl')
print(job.relative_to(root),hashlib.sha256(rollout.read_bytes()).hexdigest())
commands=[]
for idx,line in enumerate(rollout.read_text().splitlines()):
    if idx not in (42,49,145,175,213,238,246,262,307,357,438):continue
    p=json.loads(line)['payload']
    raw=p['input'].split('cmd:`')[1].split('`')[0]
    assert not re.search(r'(?<!\\)\\[^\\]',raw)
    lines=raw.replace('\\\\','\\').splitlines()
    for row in lines:
        if row.startswith(('PYTHONPATH','cd /workspace','python3 -m py_compile')):break
        if not row.startswith('cp '):commands.append(row.replace('/workspace/',''))
# Execute only the locally reviewed replay after matching it against the record.
script=(base/'r1/replay.sh').read_text()
assert commands==script.splitlines()
with tempfile.TemporaryDirectory() as d:
    for folder in ['scene','gaussian_renderer']:
        shutil.copytree(root/'easy-pool'/(base.name+'__round-0')/'environment'/folder,Path(d)/folder)
    subprocess.run(['bash','-e'],input=script,text=True,cwd=d,check=True,stdout=subprocess.DEVNULL)
    for p in sorted(Path(d).rglob('*.py')):
        rel=p.relative_to(d)
        assert p.read_bytes()==(base/'a-controls/r0_winner'/rel).read_bytes()
        print(rel,hashlib.sha256(p.read_bytes()).hexdigest())
