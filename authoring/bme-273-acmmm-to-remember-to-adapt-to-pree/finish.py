"""Publish the private status only after all mechanical checks pass."""
from report import a, cap, controls, failures, json, logs, main, margins, oracles, read, scores, task

for n in oracles + ['original', 'pilot']:
    r = read(n)
    assert r['reward'] == 1 and r['counts']['pass'] == 22, n
    assert r['elapsed_sec'] <= 120 and r['container_peak_bytes'] <= 3*1024**3
    assert len(r['metrics']['regimes']) == 12
    assert all(v['n_pairs'] == 192 and not v['guard_failures'] for v in r['metrics']['regimes'].values())
for suite in ('dev', 'fresh'):
    checks = read(suite+'-check')
    assert len(checks) == 12 and all(c['pairs'] == 192 and c['updates'] > 0 for c in checks.values())
    for key in ('pooled', 'regimes'):
        assert read(suite+'1')['metrics'][key] == read(suite+'2')['metrics'][key]
    assert all(15 <= m <= 24 for m in margins(suite+'1')), margins(suite+'1')
assert scores('original') == scores('dev1')
for n in controls:
    assert read(n)['reward'] == 0 and read(n)['counts']['total'] == 22
    assert read(n)['families']['source_integrity']['pass'] == 2
strong = failures('strong_competent_baseline')
assert sum(len(v)>=2 for v in strong.values()) >= 4
main()
seed = json.loads((a/'seed_spec.json').read_text())
status = dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
              repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
                  'Spatial RGB optical density demixing for contactless pulse readout',
                  'Source-free calibration across recurring camera domains',
                  'Temporal and spectral uncertainty with grouped Fisher protection',
                  'Gradient conflict rejection on spatial crops and moving teacher',
                  'Blind exposure pulse gain, interference and Hann spectrum verification'],
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(bool(v) for v in strong.values()),
              strong_baseline_regimes_over_multiple_caps=sum(len(v)>=2 for v in strong.values()),
              docker_oracle_rewards=[read(n)['reward'] for n in oracles],
              original_verifier_reward=read('original')['reward'],cases_per_run=22,
              peak_verifier_seconds=max(read(n)['elapsed_sec'] for n in oracles),
              fresh_headroom_percent=[round(f(margins('fresh1')),3) for f in (min,max)])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
