from contextlib import redirect_stdout
from io import StringIO
import os
out=StringIO()
with redirect_stdout(out):
 exec((__import__('pathlib').Path(__file__).parent/'check.py').read_text())
a=root.parent
seed=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','paired_gn']
lines=[];times=[];margin=[];peak=[];ratios=[]
for suite,rs in [('final',['oracle1','oracle2']+controls),('fresh',['oracle1','oracle2'])]:
 for r in rs:
  cases,d=read(suite,r)
  passed=sum(c['pass'] for c in cases)
  failed=[c for c in cases if not c['pass']]
  groups={c['family'] for c in failed if c['family'].startswith('replay')}
  specimens={c['name'].split('/')[0] for c in failed if '/' in c['name']}
  pool=sum(c['family']=='pooled' for c in failed)
  sec=int(d['elapsed_ns'])/1e9
  peak.append(int(d['peak_bytes']))
  lines.append(f"| {suite} | {r} | {passed} | {len(failed)} | {len(specimens)} | {len(groups)} | {pool} | {d['reward']} | {sec:.3f} | {peak[-1]} |")
  if r.startswith('oracle'):
   times.append(sec)
   assert d['reward']=='1.0' and sec<120
   ratios.extend(c['max_ratio'] for c in cases if 'max_ratio' in c)
   v=summary(cases)
   margin.extend(100*(1-y/limits[k]) for k,y in v.items())
  else:
   assert d['reward']=='0.0'
   if r in controls[-2:]:
    assert all('value' in c and c['value'] is not None for c in failed)
    assert len(groups)==6 and pool==6
    assert all(sum(c['family']==f for c in failed)>=2 for f in groups)
    if r==controls[-2]:strong=len(specimens)
assert len(ratios)==48
fresh=int((root/'fresh.seed').read_text())
report=f"""# Role A repair 2 · paired suturing calibration

The original reaction estimator passed twice in B's audit. The previous unobserved preload discrepancy set nearly the entire error budget. Tightening any old ceiling enough to reject that estimator would have removed the required oracle margin. Here the clamp change between two recorded maneuvers is observable. The much smaller reseating uncertainty remains in the replay. Two short-duration tissue ceilings were relaxed slightly, from 0.014 and 0.0155 to 0.0141 and 0.0156. No ceiling was tightened.

## Execution and evidence

Each specimen uses the same drive at two clamp settings. One capture measures tool reactions. The other measures phase-limited three-axis marker velocities. The exposures are synchronized across captures. The driver runs a separate held-out maneuver with the submitted vector. Both raw and exposed reactions contribute to scoring. The verifier uses the independent B observer, checks all submitted contact steps and requires a full midpoint replay before accepting the result. The Part III scatter and gather, Part IV arc and strand queries and accumulated reaction moments remain on the simulation path. See PROVENANCE.md for the source pin and corrections.

The C++ solver carries per-particle relaxing stress through the 512-point, 16³ grid engine. It eliminates nodal velocities, solves a coupled rigid system and tests the unilateral limb and payout states using endpoint compliance. The reference in r2/generator instead imposes those states directly in the rigid equations. The oracle decodes filter histories and fits reaction parameters, drift and fractional lags. Within-image velocity differences cancel common registration modulo the instrument period. A robust search over signed clamp changes relinearizes the full optical simulation around successive candidates. Neither the oracle nor the controls receive replay traces during fitting.

The exact B control in a-controls/strong_competent_baseline retains identify.cpp SHA-256 712e73427f8781f406a2ee712801843d8b36343d83447bf9284064841ec0684d and both independent mechanics headers. Its 64-path bandwidth search and twelve robust Gauss–Newton updates use both tools. The paired_gn control adds a second nonlinear fit with pairwise registration cancellation, nearest-period residuals, annealed robust weights and projection to the permitted signed shifts. In a preliminary unwrapped acquisition this approach passed 115/115. In the final acquisition both controls complete all physical calls and fail quantitative gates. The static control uses full mechanics and midpoint parameters. The standalone control builds and exercises a working simulator outside the supplied sources. The grader rebuilds from the submitted extensions, so this executable cannot substitute for them. Nop keeps the starter.

## Docker receipts

Each row is a separate offline arm64 container with two CPUs and 3 GiB memory including compilation, no swap allowance beyond that cap and no GPU. Peak is the container cgroup memory.peak reading, measured before exit. Harbor's required 4096 MB setting remains unchanged. These are Docker runs, not new native Harbor jobs. Measured intervals cover tests/test.sh. Worst oracle time was {max(times):.3f} s, leaving {600/max(times):.2f}× against 600 s. The one-frame interface smoke passed before and after solution installation.

| Suite | Run | Pass | Fail | Failed specimens | Failed durations | Failed pooled | Reward | Seconds | Peak bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(lines)+f"""

## Acceptance margins

The 115 checks comprise one build, twelve each of midpoint, fit and scored physics, 72 individual errors and six pooled errors. All four oracle runs passed every discrete gate. Largest midpoint discrepancy as a fraction of tolerance was {max(ratios):.8g}. Safety invariants are pass/fail requirements on every invocation. A pair of runs agreed exactly on all non-timing case data for each panel.

Cells show the maximum of two specimen errors at each duration or the mean over all twelve for pooled, followed by 100 × (1 − error / limit). Across the 84 binding comparisons the range is {min(margin):.3f}% to {max(margin):.3f}%. Individual scores and limits are in r2/final-results and r2/fresh-results.

| Panel | Gate | Tissue | Interface | Linear | Moment | Marker | Deformation |
|---|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(s for s in out.getvalue().splitlines() if s.startswith('|'))+"""

## Control failures by duration

Counts below are failed specimen gates out of two, with one gate per column for pooled.

| Method | Gate | Tissue | Interface | Linear | Moment | Marker | Deformation |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for r in controls[-2:]:
 cases,_=read('final',r)
 for f in sorted({k[0] for k in limits}):
  report+=f"| {r} | {f} | "+' | '.join(str(sum(not c['pass'] and c['family']==f and c['name'].split('/')[-1]==ax for c in cases)) for ax in axes)+' |\n'
report+=f"""
## Reproduction and scope

The development panel uses seed 5160293 and the independent stress draw uses {fresh}. Both preserve six protocol strata including marker identities, nominal specimen centers, reseating signs and base replay paths. They redraw particle jitter, parameter perturbations, clamp changes, drive excitation, replay speed jitter, clock histories, missingness and contamination. This tests new realizations within those strata. It does not establish transfer to arbitrary new rig designs. The r2/audit.py checks distinct records, schedules, preload magnitudes, visibility, phase range, limits and replay shape. PUBLIC-HANDOFF.md records the anonymity scan and complete public hashes.

From the private authoring directory use bash r2/build.sh, bash r2/gen.sh wrapped 5160293 and bash r2/gen.sh fresh {fresh}. Run python3 r2/audit.py, bash r2/run.sh final oracle1 oracle2 {' '.join(controls)} and bash r2/run.sh fresh oracle1 oracle2. Use python3 r2/check.py to verify numerical repeatability and margins. Remove the dev tag after testing.
"""
(a/'A-REPORT.md').write_text(report)
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],round=2,
 real_system_mechanisms=['3D affine material point transfers and relaxing finite-strain stress','Simultaneous needle and strand contact with shared irreversible clutch payout','Paired preload inference with switching reaction filters and phase-limited optical marker tracking','Independent physical replay and per-step momentum, energy and volume checks'],
 wrong_controls_failed=len(controls),strong_baseline_failed_regimes=6,strong_baseline_failed_specimens=strong,
 controls={r:0.0 for r in controls},oracle_runs_passed=4,oracle_checks_per_run=115,oracle_worst_wall_sec=max(times),verifier_headroom_factor=600/max(times),peak_bytes=max(peak),margin_percent=[min(margin),max(margin)],dev_seed=5160293,fresh_seed=fresh,verification='r2/verification.log')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
