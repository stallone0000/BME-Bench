from validate import *
from pathlib import Path
import json
def table_row(*cols):
    return '| '+' | '.join(map(str,cols))+' |\n'
def score_group(r,name):
    return [next(c for c in r['cases'] if c['name']==('pooled_sla_' if name=='Pooled' else 'regime_sla_'+name+'_')+ax)['info'] for ax in axes]
runs={n:read(n) for n in ('oracle_dev','oracle_dev2','oracle_fresh','oracle_fresh2')}
ctrl=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','white_noise']
controls={n:read(n) for n in ctrl}
path=a/'r1'
s=(path/'intro.md').read_text()
s+="""
## Frozen measurements

The development base is 765381 and the independent fresh base is 89273005. Each base covers six groups of 14 disjoint seeds. Each rerun used a new container. All per-scan and aggregate numerical checks matched between runs at each base. The worker also passed the first-scan replay at the end of every oracle run.

| Run | Checks | Reward | Elapsed s | 540 s margin | Peak sum MiB | Min headroom | Max headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for n,r in runs.items():
    sec=r['resource']['elapsed_sec']
    s+=table_row(n,r['counts']['pass'],'1.0',sec,f'{540/sec:.2f}×',r['resource']['total_peak_mib'],f'{min(margins(r)):.2f}%',f'{max(margins(r)):.2f}%')
s+="""
| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for name in limits:
    for ax,x,y in zip(axes,score_group(runs['oracle_dev'],name),score_group(runs['oracle_fresh'],name)):
        s+=table_row(name,ax,x['ceiling'],f"{x['value']:.6f}",f"{x['headroom_pct']:.2f}%",f"{y['value']:.6f}",f"{y['headroom_pct']:.2f}%")
s+="""
The arithmetic mean of each column of family limits exceeds its pooled limit. Thus a pooled check can fail independently even when all its family checks pass. The checks use unrounded values.

## Controls

All controls ran through the same Docker scanner, private test entry point and development workload. The failed-regime count includes only completed regimes that violated numeric score limits. Dashes indicate unavailable metrics.

| Control | Reward | Passed | Failed regimes | Field | Multicoil | Image | Detail | Noise gain | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for n,r in controls.items():
    values=[f"{r['pooled'][k]['value']:.6f}" if r['pooled'] else '—' for k in axes]
    s+=table_row(n,'0.0',str(r['counts']['pass'])+'/'+str(r['counts']['total']),len(regimes(r)) if r['pooled'] else '—',*values,r['resource']['elapsed_sec'])
s+="""
* `r0_winner` contains the unchanged modules recovered from all eight recorded file edits against the archived starter. The trial did not include a workspace snapshot. The replay helper compares both reconstructed files byte for byte. The winning code's global echo model, nominal maps and white-noise regularizer see the new data through the original call signature. It completed all 84 scans and the repeat in 499.837 s, passed integrity and resource checks, failed all 35 score limits and exceeded the local noise cap on 29 scans.
* `strong_competent_baseline` uses polarity-invariant initialization, robust separate parity intercepts, spatial regularization, Huber-weighted alternating gain estimation and the covariance-aware coherent bank. It completes all scans and meets noise limits. It misses the field, multicoil, image and detail ceilings in all six families.
* `decoupled_or_static` uses the reference field and kernel procedure but pools pilot estimates in the log domain into one static gain per channel.
* `standalone_bypass` provides a separate adjoint reconstruction and a callable identity-bank fallback with an echo-pair field. It misses the calibration path probe and numeric limits.
* `nop` leaves the starter untouched. It fails at the first unimplemented method.
* `white_noise` keeps both latent-state estimators and fits the bank with an identity noise model. All pooled limits pass. It fails exactly one of 123 checks, the Coupling noise bound (0.683917 versus 0.58).

## Audit and handoff

The private `a-controls/audit.py` tests geometry, the nominal voxel response, full complex forward and clean target samples, gather/kernel contraction, dense DFT normal equations, correlated gain and cancellation versus overload at clipped taps. The test and replay logs are under `r1/`. The manifest script checks the entire task tree for identity strings, external paths, source links, archives and symlinks. PUBLIC-HANDOFF.md covers the nine public files. The full task digest is in task.sha256.

Use `r1/run_all` for Docker reproduction and `python3 -B r1/validate.py` to check the saved logs. The helper uses the requested ARM64 image tag, two CPUs, four thread environment caps at two, no network, a 3 GiB cgroup, automatic removal and a container cleanup trap. The scanner and worker share a container. This provides a numerical submission boundary, without sandboxing malicious root code. Earlier B and C reports describe Round 0. The image was removed and no task containers remained. An independent Round 1 review is pending.
"""
(a/'A-REPORT.md').write_text(s)
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,regimes=6,scans=84,score_limits=35,
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(regimes(controls['strong_competent_baseline'])),
              controls={n:dict(reward=0.0,failed_scored_regimes=len(regimes(r)) if r['pooled'] else None) for n,r in controls.items()},
              oracle={n:dict(reward=1.0,elapsed_sec=r['resource']['elapsed_sec'],min_margin_pct=round(min(margins(r)),3),max_margin_pct=round(max(margins(r)),3)) for n,r in runs.items()},
              minimum_runtime_factor=round(540/max(r['resource']['elapsed_sec'] for r in runs.values()),2))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
