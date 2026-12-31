import report as r
import json
for suite in ('locked','unseen'):
    for result in r.results[suite]:
        assert result['elapsed_ms'] <= 120000
        assert result['peak_bytes'] <= 3*1024**3
        assert 0.7 <= min(result['gain']) <= max(result['gain']) <= 1.3
        assert all(15 <= r.margin(x,y) <= 24 for x,y in zip(result['pool'],r.pool))
        assert all(x<=y for x,y in zip(result['peak'],r.peak))
n=r.count(r.strong)
assert n>=4
s=r.seed
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],
            gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],
            real_system_mechanisms=[
            'Paired respiratory acquisition with moving acoustic paths and lung leakage',
            'Zero-phase phone bandwidth alignment and event-preserving recovery',
            'Event-free target statistics and source-only pre-patch frequency transfer'],
            wrong_controls_failed=len(r.wrong),strong_baseline_failed_regimes=n)
(r.here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
