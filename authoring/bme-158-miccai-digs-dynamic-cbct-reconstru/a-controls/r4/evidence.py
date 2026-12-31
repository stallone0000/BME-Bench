"""Audit the exact archived control and calibration history without touching the original receipts."""
from verify import *
from lock import read,exposures
original=Path("results/ctrl6")
for line in (original/'inputs.sha256').read_text().splitlines():
    digest,filename=line.split('  ',1)
    p=Path(filename)
    if p.parent.name=='tests': p=Path('pilot',p.name)
    elif p.parent.name=='solution': p=Path('r3.sh')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,p
d=json.loads((original/'logs/verifier/results.json').read_text())
assert d['counts']['pass']==19 and d['reward']==1
assert [c['metrics'] for c in d['cases'][4:16]]==read('ctrl6')
scored=json.loads(Path('ctrl6-scored.json').read_text())
for source in scored.values():
    assert source['failed_regimes']==12 and source['reward']==0
    assert len(source['failed_axes'])==5
for m,n,c in zip(read('ctrl6'),exposures,scored['fresh_docker']['scans'],strict=True):
    for k in keys:
        assert m[k]==c['errors'][k] and c['limits'][k]==limit(cap,k,dict(m,nt=n))
    assert set(c['misses'])=={k for k in keys if c['errors'][k]>c['limits'][k]}
    assert 'preview_peak5' not in c['misses']
assert Path('cross.log').read_text().count('identical 32')==12
print('Both ctrl6 receipts reconcile to twelve rejected scans each.')
offsets=set()
for phase in ['initial','second','third','.']:
    folder=Path(phase)
    delta=int((folder/'unseen.offset').read_text())
    assert delta not in offsets and delta not in [0,1683943272,1111111111]
    offsets.add(delta)
    assert (folder/'unseen.offset').stat().st_mtime>(folder/'frozen.time').stat().st_mtime
    hashcheck(t,[line for line in (folder/'frozen.sha256').read_text().splitlines() if 'solution/solve.sh' in line or 'phantom_sim.py' in line])
    if phase!='.':
        prior=json.loads((folder/'unseen1/logs/verifier/results.json').read_text())
        assert prior['reward']==1.0
print('Four distinct post-freeze draws with the same reference and phantom.')
