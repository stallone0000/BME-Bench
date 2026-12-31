import contextlib, io, json, runpy
from pathlib import Path
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    env=runpy.run_path('report.py')
results=env['results']
for name in env['suites']:
    r=results[name]
    assert r['sec']<=120 and r['peak']<=3*2**30
    for key in ('pool','worst'):
        margins=[1-v/l for v,l in zip(r[key],env['limits'](key.upper()))]
        assert all(.15<=m<=.28 for m in margins), (name,key,margins)
        if key=='pool':
            assert sum(m<=.24 for m in margins)>=4
strong=results['strong_competent_baseline']
fails=sum(n>=2 for n in env['counts'](strong))
assert fails>=4
seed=json.loads(Path('seed_spec.json').read_text())
out={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
out.update(status='ready_for_b',commit_sha=seed['head_sha'],gpu_required=False,
           real_system_mechanisms=['four-direction selective spatial scans','causal descriptor bank and dynamic template retrieval','in-plane ultrasound tip tracking under motion and shadow','bounded two-frame latency compensation'],wrong_controls_failed=4,strong_baseline_failed_regimes=fails)
Path('A-REPORT.md').write_text(buf.getvalue())
Path('A-STATUS.json').write_text(json.dumps(out,indent=2)+'\n')
