"""Audit a frozen Round 2 set of Docker runs."""
from pathlib import Path
import json,hashlib,subprocess,sys
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
subprocess.run([sys.executable,'provenance_check.py'],check=True,cwd=w)
controls='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
oracle=['oracle/locked','oracle/subjects','oracle/reacquired']
runs=oracle+[k+'/locked' for k in controls]
subprocess.run([sys.executable,'check.py',*runs],check=True,cwd=w)
m=json.loads((w/'metrics.json').read_text())
for run,d in m.items():
    results=json.loads((w/run/'logs/verifier/results.json').read_text())
    cases=results['cases']
    assert len(cases)==19 and all('verifier_fatal' != c['id'] for c in cases)
    assert (w/run/'image.txt').read_text()==(w/'oracle/locked/image.txt').read_text()
    def check_sources():
        for l in (w/run/'inputs.sha256').read_text().splitlines():
            h,p=l.split('  ',1)
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    check_sources()
    if run.startswith('oracle/'):
        assert d['reward']==1 and d['runtime_factor']>=4 and all(c['passed'] for c in cases)
        assert max(c['metrics']['cli_elapsed_sec'] for c in cases[4:16])<=45
        assert len(d['margin_pct'])==6
        assert sum(c['metrics']['short_arc'] for c in cases[4:16])==3
        assert sum(c['metrics']['half_fan'] for c in cases[4:16])==2
        # Audit every binding margin and report each secondary overage separately.
        # The tighter limit on each error must land inside 15-24%.
        for k,v in d['margin_pct'].items():
            assert 15<=min(v)<=24,(run,k,v)
            if run in ('oracle/locked','oracle/subjects'):
                assert max(v)<=28,(run,k,v)
            if max(v)>28: print('SECONDARY ABOVE 28%',run,k,v)
    else:
        assert d['reward']==0 and d['failed_scans']>=4
    if run.startswith('strong_'):
        assert d['failed_families']>=4
        assert all(c['checks'].get('dynamic_backward') and c['checks'].get('panel_parity') for c in cases[4:16])
        assert len(d['means'])==6 and any(n>=4 for n in d['failures_by_metric'].values())
    if run.startswith('standalone'):
        assert all('bypassed FFD.forward' in c.get('error','') for c in cases[4:16])
    if run.startswith('r1_winner'):
        assert d['failures_by_metric']['preview_peak5']==12
        assert all(c['checks']['live_panel_ok'] for c in cases[4:16])
        assert cases[0]['passed'] and cases[1]['passed'] and cases[3]['passed']
        assert 'Relative opacity error' in cases[2]['error']
    if run.startswith('decoupled'):
        assert len(d['means'])==6 and d['failures_by_metric']['tracking_mm']>=4
src=task/'tests'
for f in src.glob('*'):
    g=w/'holdback'/f.name
    import re
    if f.name=='phantom_sim.py':
        offset=int((w/'holdback.offset').read_text())
        ids=re.findall(r'            seed=(\d+),',f.read_text())
        held=re.findall(r'            seed=(\d+),',g.read_text())
        assert len(ids)==12 and set(ids).isdisjoint(held)
        assert re.sub(r'            seed=(\d+),',lambda m:f'            seed={int(m[1])+offset},',f.read_text())==g.read_text()
    else:
        assert f.read_bytes()==g.read_bytes()
shot_offset=int((w/'noise.offset').read_text())
for f in src.glob('*'):
    other=w/'noise'/f.name
    expected=f.read_text()
    if f.name=='phantom_sim.py':
        assert shot_offset!=offset and set(ids).isdisjoint(str(int(i)+shot_offset) for i in ids)
        expected=expected.replace('    # 6. Apply exact physical acquisition law',f'    rng = np.random.RandomState(spec.seed + {shot_offset})\n    # 6. Apply exact physical acquisition law')
    assert expected==other.read_text()
print('Validated eight Docker receipts, scanner seed separation and all binding margins.')
