"""Verify the archived solver control from its completed workspace edits."""
from pathlib import Path
import subprocess, tempfile, shutil, json
d=Path(__file__).resolve().parent
a=d.parent
root=a.parents[1]
job=root/'synth/harbor-jobs/bme-sol-bme-220-bioinformati-pro-r1-a1-1798636362'
lines=next(job.glob('*/agent/sessions/*/*/*/*.jsonl')).read_text().splitlines()
with tempfile.TemporaryDirectory(dir=d) as folder:
    target=Path(folder)
    shutil.copytree(root/'easy-pool'/(a.name+'__round-1')/'environment/core',target/'core')
    for i in [32,49,81,98,121,134,165,182,201,218,229,316]:
        cmd=(d/str(i)).read_text()
        item=json.loads(lines[i])['payload']['item']
        assert item['command'][-1]==cmd and item['exit_code']==0
        cmd=cmd.split('which c++')[0].split('python3 smoke.py')[0].split('PYTHONPATH=/workspace')[0]
        cmd=cmd.replace('/tmp/replay-', './replay-')
        subprocess.run(['bash','-ec',cmd],cwd=target,check=True)
    sizes=json.loads(lines[347])['payload']['item']['aggregated_output']
    for f in ['fim.py','modules.py','replay.cpp','replay.py']:
        p=target/'core'/f
        assert f'/workspace/core/{f} {p.stat().st_size}\n' in sizes
        assert p.read_bytes()==(a/'a-controls/r1_winner/core'/f).read_bytes()
        print(f,p.stat().st_size,'bytes match')
