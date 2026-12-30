from pathlib import Path
import json, shlex, shutil, subprocess, hashlib, tempfile
here=Path(__file__).resolve().parent
a=here.parent
trial=next(Path("synth/harbor-jobs/bme-sol-bme-104-ieeetmi-landmark-r1-a1-1798579249").glob('*j8adyVa'))
log=trial/'agent/codex.txt'
commands={}
for line in log.read_text().splitlines():
    if not line.startswith('{'):continue
    j=json.loads(line)
    d=j.get('item',{})
    if j['type']=='item.completed' and d.get('type')=='command_execution':
        commands[int(d['id'].split('_')[1])]=shlex.split(d['command'])[2]
script='set -eu\n'
for idx in (11,13,23,26,29,36,40,47,49,54,60,63,68,74):
    cmd=commands[idx]
    if idx!=74:
        cmd=cmd[:cmd.rindex('\nPY\n')+3]
    else:cmd=cmd.splitlines()[0]
    script+=f'# item_{idx}\n'+cmd.replace('/tmp/registration_with_outline.py','registration_with_outline.py')+'\n'
(here/'edits.sh').write_text(script)
dst=a/'a-controls/r1_winner/models'
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)/'models'
    d.mkdir()
    for name in ('matching.py','deform.py'):
        shutil.copyfile(Path('easy-pool')/(a.name+'__round-1')/'environment/models'/name,d/name)
    subprocess.run(['bash',here/'edits.sh'],cwd=tmp,check=True)
    for p in sorted(d.iterdir()):
        if not (dst/p.name).exists():shutil.copyfile(p,dst/p.name)
        assert (dst/p.name).read_bytes()==p.read_bytes()
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)
if (here/'recovered.json').exists():
    orig=json.loads((trial/'verifier/results.json').read_text())
    copy=json.loads((here/'recovered.json').read_text())
    for key in ('cases','counts','families'):assert orig[key]==copy[key]
    print("Original cases exactly reproduced",orig['counts'])
