"""Check winning source reconstruction and archived behavioral fingerprint."""
from pathlib import Path
import subprocess, tempfile, json, hashlib
here = Path(__file__).resolve().parent
author = here.parent
bench = author.parents[1]
job=Path('/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-239-naturecommun-a-s-r1-a1-1798643091/bme-239-naturecommun-a-spatial-l__fFUw5pN')
raw=job/'agent/codex.txt'
script=subprocess.check_output(['python3',str(here/'recover.py'),str(raw)])
assert script==(here/'recover.sh').read_bytes()
print(hashlib.sha256(raw.read_bytes()).hexdigest(), 'recorded trajectory')
with tempfile.TemporaryDirectory(dir=here) as tmp:
    subprocess.run(['bash','-e',str(here/'recover.sh')],cwd=tmp,check=True)
    for name,size in [('spatial_align.c',6280),('caller.py',6770),('umi_filtering.py',21267)]:
        ref=(author/'a-controls/r1_winner'/name).read_bytes()
        assert len(ref)==size and ref==(Path(tmp)/name).read_bytes()
        print(hashlib.sha256(ref).hexdigest(), name, size)
r0=json.loads((job/'verifier/results.json').read_text())
replay=json.loads((here/'replay/results.json').read_text())
assert replay['reward']==r0['reward']==1 and replay['counts']==r0['counts']
for k in ('metrics','families','cases'):
    assert replay[k]==r0[k],k
print('All archived cases reproduce, including unrounded panel scores')
