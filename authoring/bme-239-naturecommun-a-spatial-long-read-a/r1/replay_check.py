"""Check winning source reconstruction and archived behavioral fingerprint."""
from pathlib import Path
import subprocess, tempfile, json, hashlib
here = Path(__file__).resolve().parent
author = here.parent
bench = author.parents[1]
job=bench/'synth/harbor-jobs/bme-sol-bme-239-naturecommun-a-s-r0-a1-1798639200/bme-239-naturecommun-a-spatial-l__uue2iTC'
raw=job/'agent/trajectory.json'
script=subprocess.check_output(['python3',str(here/'recover.py'),str(raw)])
assert script==(here/'recover.sh').read_bytes()
print(hashlib.sha256(raw.read_bytes()).hexdigest(), 'recorded trajectory')
with tempfile.TemporaryDirectory(dir=here) as tmp:
    subprocess.run(['bash','-e',str(here/'recover.sh')],cwd=tmp,check=True)
    for name,size in [('tag_alignment.c',7104),('caller.py',2728),('umi_filtering.py',15824)]:
        ref=(author/'a-controls/r0_winner'/name).read_bytes()
        assert len(ref)==size and ref==(Path(tmp)/name).read_bytes()
        print(hashlib.sha256(ref).hexdigest(), name, size)
r0=json.loads((job/'verifier/results.json').read_text())
replay=json.loads((here/'replay/results.json').read_text())
assert replay['reward']==r0['reward']==1 and replay['counts']==r0['counts']
for k in ('regimes','aggregates','cases'):
    assert replay[k]==r0[k],k
print('All archived cases reproduce, including unrounded panel scores')
