import json
from validate import *
check()
names=['r1_winner','strong_competent_baseline','decoupled_or_static','greedy','standalone_bypass','nop']
runs=['dev-1','dev-2','validation-1','validation-2']
v=load('dev-1')
w=load('validation-1')
elapsed=max(load(x)['elapsed_sec'] for x in runs)
m=margins(v)+margins(w)
status=json.loads((a/'r1/A-STATUS.json').read_text())
status.pop('validation_seed')
status.pop('dev_seed')
status.update(status='ready_for_b',round=2,
  real_system_mechanisms=['single-target TF/RE atlas with Fisher retention and motif Laplacian',
    'binding-dependent context switches and cohort-specific response transport',
    'causal delayed cross-correlated chamber records with shared damage',
    'barcode registration and polarity transitions',
    'signed network allocations and held-out expression'],
  dev_seeds=seeds((t/'tests/verify_worker.py').read_text()),
  validation_seeds=seeds((r/'fresh-tests/verify_worker.py').read_text()),
  streams_per_regime=1280,committed_releases=30720,checks_per_run=45,
  wrong_controls_failed=len(names),control_rewards={x:load(x)['reward'] for x in names},
  strong_baseline_failed_regimes=sum(n>0 for n in failures(load(names[1]))[:4]),
  oracle_rewards={x:load(x)['reward'] for x in runs},min_headroom_pct=min(m),
  max_headroom_pct=max(m),min_runtime_ratio=580/elapsed,slowest_oracle_sec=elapsed,
  max_peak_rss_mib=max(load(x)['peak_rss_mib'] for x in runs),
  archived_winner_replay=load('archived')['reward'],r1_winner_failed_ceilings=sum(failures(load(names[0]))))
report=(r/'notes.md').read_text()
report+='\n## Docker evidence\n\n'
report+='| Run | Reward | Passed | Seconds | Peak MiB | Failed ceilings by regime, then pooled |\n|---|---:|---:|---:|---:|---|\n'
for name in ['archived']+names+runs:
    d=load(name)
    fails=' / '.join(map(str,failures(d))) if name not in names[-2:] else 'entry points absent'
    report+=f"| {name} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {d['elapsed_sec']:.2f} | {d['peak_rss_mib']:.2f} | {fails} |\n"
report+='\n## Frozen loss table\n\n'
report+='| Scope and readout | Limit | Dev | Dev margin | Fresh | Fresh margin | R1 winner | Strong control |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for c in v['cases']:
    if 'loss' not in c['details']:continue
    key=c['id']
    lim=c['details']['limit']
    x,y,u,b=[losses(d)[key] for d in (v,w,load(names[0]),load(names[1]))]
    report+=f'| {key} | {lim:.3f} | {x:.6f} | {100*(1-x/lim):.2f}% | {y:.6f} | {100*(1-y/lim):.2f}% | {u:.6f} | {b:.6f} |\n'
report+=f"""
Both independent executions on each panel matched on all 25 numeric losses. Headroom is 100 × (1 − loss / ceiling). Across both panels it ranged from {min(m):.3f}% to {max(m):.3f}%. The slowest oracle used {elapsed:.2f} seconds, leaving a factor of {580/elapsed:.2f} against the worker limit and {600/elapsed:.2f} against the outer timeout. RSS and runtime are hard resource caps. The headroom band applies to the five scientific losses at each scope.

Development seeds were {status['dev_seeds']}. The validation seeds were {status['validation_seeds']}. These measures cover the specified streams only. No solver success rate is inferred from the controls.

## Reproduction

From the repository root, build the environment with tag `bmebench-a-{a.name}:r2`. The private runner `r2/evaluate` accepts the run names in the table except archived. For archived use `run` with command `bash /controls/r1_winner/install && bash /tests/test.sh` and the absolute archived tests directory as its third argument. All manual runs use automatic removal, a unique container name, two CPUs, all four requested thread environment settings, a 4 GiB memory limit and disabled networking. The verifier uses one Torch thread. The build uses the local ARM64 compbio image. The private `r2/validate.py` checks task and control hashes, archived replay, published thresholds, holdout-only seed differences, deterministic losses, resource headroom, and control failures. Raw evidence is in `r2/<run>/`. The final manual tag was removed after verification.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
