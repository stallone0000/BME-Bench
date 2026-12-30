"""Render the measured sections of the private handoff from the Docker receipts."""
import json
from audit_files import here, task, author, seed, sha
from verify_evidence import verify, controls, positives, margins

data, violations = verify()
costs = {run: d['diagnostics'].get('sla_summary', {}) for run, d in data.items()}
resources = {run: d['diagnostics']['resources'] for run,d in data.items()}
headroom = {run: margins(data[run]) for run in ('dev','unseen')}
all_margins = [m for run in headroom.values() for pair in run.values() for m in pair]
status = dict(status="ready_for_b", task_id=seed["task_id"], subdomain=seed["subdomain"], stack=seed["stack"],
              round=1, gpu_required=False, platform="linux/arm64", repo_url=seed["repo_url"], commit_sha=seed["head_sha"],
              real_system_mechanisms=["3D NIfTI harmonization and site quarantine", "Private voxel-weighted fingerprint pooling",
                  "Authenticated federated training with offline, stale and recovered updates", "Native-space segmentation and checkpoint replay",
                  "Physical MONAI metrics and tolerance-aware multi-site ranks", "Causal nonrigid CT registration with positive Jacobians"],
              wrong_controls_failed=len(controls), strong_baseline_failed_regimes=len(violations),
              deployments=6, clinical_and_system_hurdles=12, acquisition_schedules=3,
              phase_commits_per_run=324, oracle_passed_cases=47, total_hidden_cases=47,
              rewards={run:d['reward'] for run,d in data.items()},
              unseen_seed_offset=data['unseen']['offset'], headroom_percent=[min(all_margins),max(all_margins)],
              headroom_by_suite_percent=headroom,
              max_oracle_verify_sec=max(resources[r]['elapsed_sec'] for r in positives),
              max_oracle_rss_gib=max(resources[r]['total_rss_gib'] for r in positives),
              max_oracle_cgroup_gib=max(data[r]['peak'] for r in positives),
              evidence='a-controls/repair-results', solution_sha256=sha(task/'solution/solve.sh'))
status['minimum_runtime_factor'] = 1200/status['max_oracle_verify_sec']
lines = ['## Measured Docker results','',
         '| Run | Reward | Passed | Seconds | RSS GiB | Cgroup GiB | Overlap | Safety | Occupancy | EPE mm | Log J | HU |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for run, d in data.items():
    r = resources[run]
    c = d['counts']
    row = [run,str(d['reward']),f"{c['pass']}/{c['total']}",str(r['elapsed_sec']),str(r['total_rss_gib']),f"{d['peak']:.4f}"]
    row.extend([f"{s['pooled']:.6f}" for s in costs[run].values()] or ['—']*6)
    lines.append('| '+' | '.join(row)+' |')
lines.extend(['','The run table shows pooled costs. A dash means that the verifier could not score all six deployments. The resource columns give the contract RSS measurement and the separate Linux memory.peak reading.','',
              '## Quantitative margins','',
              'Margin is `100 × (1 − cost / limit)` on the unrounded value. Worst means the maximum across deployments.','',
              '| Axis | Statistic | Limit | Dev | Margin | Fresh | Margin |',
              '|---|---|---:|---:|---:|---:|---:|'])
for axis, c in costs['dev'].items():
    for i,k in enumerate(('pooled','worst')):
        lines.append(f"| {axis} | {k} | {c[k+'_limit']} | {c[k]:.7f} | {headroom['dev'][axis][i]:.2f}% | {costs['unseen'][axis][k]:.7f} | {headroom['unseen'][axis][i]:.2f}% |")
lines.extend(['','## Control failures','',
              '| Control | Failed checks |','|---|---|'])
for name in controls:
    failed = [c['id'] for c in data[name]['cases'] if not c['passed']]
    audit = [c for c in failed if c.startswith("dep") and c[3:4].isdigit()]
    details = [c for c in failed if c not in audit]
    if audit:
        details.insert(0, f"{len(audit)} deployment checks")
    lines.append('| '+name+' | '+', '.join(details)+' |')
lines.extend(['','The following costs exceed the individual deployment limits for the strong affine control. All unit checks, workflow audits, hard motion constraints, checkpoint replays and resource checks passed for this control.','',
              '| Deployment | Cost and measured value |','|---|---|'])
for dep, axes in sorted(violations.items()):
    lines.append('| '+dep+' | '+', '.join(f"{axis} {costs['strong_competent_baseline'][axis]['per_deployment'][dep]:.6f}" for axis in axes)+' |')
lines.extend(['',f"The slowest positive run used {status['max_oracle_verify_sec']} seconds of the 1200-second budget, a factor of {status['minimum_runtime_factor']:.2f}×.",''])
lines.extend(['## Harbor 0.28.0 receipts', '', '| Agent | Reward | Checks | Verifier seconds | RSS GiB | Receipt |',
              '|---|---:|---:|---:|---:|---|'])
trials = {}
checksum = "2118f589f7809a29e5ba8f84a1bb98aefb9b638d8fff9af40720e73cf5c58992"
for path in (task.parents[1]/'synth/a-repair-jobs').glob(task.name+'*rank-*/*/result.json'):
    meta = json.loads(path.read_text())
    if meta["task_checksum"] != checksum:
        continue
    agent = meta['agent_info']['name']
    assert meta['exception_info'] is None
    d = json.loads((path.parent/'verifier/results.json').read_text())
    assert meta['verifier_result']['rewards']['reward'] == d['reward'] == float(agent == 'oracle')
    if agent == 'oracle':
        for key in ('sla_summary', 'reproducibility'):
            assert d['diagnostics'][key] == data['dev']['diagnostics'][key]
    checks = d['counts']
    res = d['diagnostics']['resources']
    receipt = str(path.parent.relative_to(task.parents[1]))
    trials[agent] = dict(receipt=receipt, reward=d['reward'], counts=checks, resources=res)
    lines.append(f"| {agent} | {d['reward']} | {checks['pass']}/{checks['total']} | {res['elapsed_sec']} | {res['total_rss_gib']} | `{receipt}` |")
assert set(trials)=={'oracle','nop'}
status['max_oracle_rss_gib'] = max(status['max_oracle_rss_gib'], trials['oracle']['resources']['total_rss_gib'])
status.update(harbor_version='0.28.0', harbor_task_checksum=checksum, harbor=trials,
              harbor_oracle_reward=trials['oracle']['reward'],harbor_nop_reward=trials['nop']['reward'])
lines.extend(['', f"Both trials completed without exceptions on task checksum `{status['harbor_task_checksum']}`. The Harbor oracle reproduced all Docker dev costs and prediction hashes.", ''])
(author/'A-REPORT.md').write_text((here/'report-notes.md').read_text()+'\n'+'\n'.join(lines))
(author/'A-STATUS.json').write_text(json.dumps(status, indent=2)+'\n')
