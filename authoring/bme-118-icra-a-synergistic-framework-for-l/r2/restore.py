"""Verify the winning source from the recorded edit commands, without executing probes."""
from pathlib import Path
import json, shlex, shutil, tempfile, subprocess
here=Path(__file__).resolve().parent
a=here.parent
root=a.parents[1]
job=root/'synth/harbor-jobs/bme-sol-bme-118-icra-a-synergist-r1-a1-1798581761/bme-118-icra-a-synergistic-frame__cgAwQbT'
items={}
for line in (job/'agent/codex.txt').read_text().splitlines():
    if not line.startswith('{'):continue
    evt=json.loads(line)
    if evt['type']=='item.completed':
        it=evt['item']
        items[int(it['id'].split('_')[1])]=it
with tempfile.TemporaryDirectory() as d:
    w=Path(d)/'wbc'
    w.mkdir()
    shutil.copyfile(root/'easy-pool'/(a.name+'__round-1')/'environment/wbc/cosserat.py',w/'cosserat.py')
    for i in [13,15,34,36,48,53,60]:
        script=shlex.split(items[i]['command'])[2]
        assert script==(here/str(i)).read_text()
        script=script.split('\npython3 smoke.py')[0].split('\nOPENBLAS')[0].replace('/tmp/','./')
        subprocess.run(['bash','-e'],input=script,text=True,check=True,cwd=d)
        if i==53:
            assert ''.join((w/name).read_text() for name in ['control_node.py','cosserat.py'])==items[56]['aggregated_output']
    for path in w.glob('*.py'):
        assert path.read_bytes()==(a/'a-controls/r1_winner'/path.name).read_bytes()
        print('Identical',path.name)
assert (job/'verifier/results.json').read_bytes()==(here/'original.json').read_bytes()==(here/'replay1/results.json').read_bytes().rstrip(b'\n')
print('Original verifier result reproduced')
