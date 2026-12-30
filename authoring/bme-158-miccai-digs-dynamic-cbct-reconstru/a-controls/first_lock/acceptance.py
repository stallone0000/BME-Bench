"""Audit a frozen Round 2 set of Docker runs."""
from pathlib import Path
import json,hashlib,subprocess,sys
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
controls='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
runs=['oracle/dev','oracle/validation','oracle/paired']+[k+'/scored' for k in controls]
subprocess.run([sys.executable,'check.py',*runs],check=True,cwd=w)
m=json.loads((w/'metrics.json').read_text())
for run,d in m.items():
    results=json.loads((w/run/'logs/verifier/results.json').read_text())
    cases=results['cases']
    assert len(cases)==19 and all('verifier_fatal' != c['id'] for c in cases)
    assert (w/run/'image.txt').read_text()==(w/'oracle/dev/image.txt').read_text()
    def check_sources():
        for l in (w/run/'inputs.sha256').read_text().splitlines():
            h,p=l.split('  ',1)
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    check_sources()
    if run.startswith('oracle/'):
        assert d['reward']==1 and d['runtime_factor']>=4 and all(c['passed'] for c in cases)
        assert max(c['metrics']['cli_elapsed_sec'] for c in cases[4:16])<=45
        for k,v in d['margin_pct'].items():
            assert min(v)>=15,(run,k,v)
            if max(v)>24:
                print("Outside single-cohort calibration band:", run,k,v)
            if run=='oracle/dev':
                assert max(v)<=24,(run,k,v)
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
    if run.startswith('decoupled'):
        assert len(d['means'])==6 and d['failures_by_metric']['tracking_mm']>=4
src=task/'tests'
for f in src.glob('*'):
    g=w/'validation'/f.name
    import re
    if f.name=='phantom_sim.py':
        offset=int((w/'validation.offset').read_text())
        ids=re.findall(r'            seed=(\d+),',f.read_text())
        held=re.findall(r'            seed=(\d+),',g.read_text())
        assert len(ids)==12 and set(ids).isdisjoint(held)
        assert re.sub(r'            seed=(\d+),',lambda m:f'            seed={int(m[1])+offset},',f.read_text())==g.read_text()
    else:
        assert f.read_bytes()==g.read_bytes()
    paired=w/'paired'/f.name
    if f.name=='phantom_sim.py':
        fold=int((w/'paired.offset').read_text())
        text=paired.read_text()
        for line in (f"        self.rng = np.random.RandomState(spec.seed + {fold})",f"    rng = np.random.RandomState(spec.seed + {fold} + 1000)"):
            assert text.count(line)==1
            text=text.replace(line+chr(10),'')
        assert text==f.read_text()
    else:
        assert f.read_bytes()==paired.read_bytes()
held=[m['oracle/validation'],m['oracle/paired']]
limits=json.loads((w/'limits.json').read_text())
# Also report the mean and the maximum over the entire 24-scan validation population.
# Each scored verifier retains its own original 12-scan gate and raw margins.
population={}
for k,(avg,cap) in limits.items():
    avg_error=sum(r['means'][k] for r in held)/len(held)
    worst_error=max(r['worst'][k] for r in held)
    margins=[100*(1-avg_error/avg),100*(1-worst_error/cap)]
    population[k]=[avg_error,worst_error,*margins]
    print('All validation scans',k,population[k])
(w/'heldout.json').write_text(json.dumps(population,indent=2)+chr(10))
print('Verified eight Docker receipts and validation seed separation.')
