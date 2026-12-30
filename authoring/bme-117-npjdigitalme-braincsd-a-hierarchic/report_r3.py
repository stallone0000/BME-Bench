from pathlib import Path
import json,math,statistics,hashlib
a=Path(__file__).resolve().parent
out=a/'r3/final'
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
names='dev1 dev2 stress1 stress2 nop standalone_bypass decoupled_or_static strong feedback'.split()
runs={n:json.loads((out/n/'results.json').read_text()) for n in names}
rewards={n:float((out/n/'reward.txt').read_text()) for n in names}
metrics='Retained Censored Run Windows Change Cohort'.split()
def scored(n):return [c for c in runs[n]['cases'] if 'value' in c]
def margins(n):return [100*(1-c['value']/c['limit']) for c in scored(n)]
def misses(n):
 return {f'R{i:02}':[c['name'] for c in scored(n) if c['family']==f'R{i:02}' and not c['passed']] for i in range(1,11)}
for name in names[:4]:
 d=runs[name]
 assert rewards[name]==1 and d['counts']['pass']==98 and d['seconds']<=120 and d['peak_bytes']<=1879048192
 assert len(scored(name))==66 and min(margins(name))>=15 and max(margins(name))<=24,(name,min(margins(name)),max(margins(name)))
 scans=[x['errors'] for x in d['cases'] if 'errors' in x]
 assert len(scans)==30
 for i,c in enumerate(scored(name)):
  rows=scans[i//6::10] if i<60 else scans
  assert abs(c['value']-math.sqrt(statistics.mean(row[i%6]**2 for row in rows)))<1e-14
for k in ('dev','stress'):assert runs[k+'1']['cases']==runs[k+'2']['cases']
for k in names[4:]:assert rewards[k]==0
failed=sum(len(v)>=2 for v in misses('strong').values())
assert failed>=4
lines=['''# Role A repair · spatial recruitment and dynamic connectivity

The six-row audit from B is the applicable failure. C reviewed an earlier design. Reusing the old draws and tightening the old limits could separate only two censored-error cells. The revised task instead makes recovery of a shared spatial state important to reconstructing individual measurements.

## System and controls

Three log echoes enter the original temporal and navigator expert routes, followed by the original six-network gain bank. The parent compares each masked result to its independent simulated readout before sending permission to reconstruct. The worker checks file hashes, module paths, inputs and ordered extraction, two temporal Pearson calls and refinement. The locked expert forwards match the pinned source by AST. The independent time-domain and adjoint checks in r3/physics.py ran in Docker on all 30 dev configurations, including transit at zero, one and the maximum. Maximum absolute readout discrepancy was 3.70e−14 or less. The largest adjoint dot-product discrepancy divided by max(1, absolute forward product) was below 1.13e−13. Both the source map and the limits of this synthetic fMRI experiment are in PROVENANCE.md. No checkpoint training, diffusion modality or patient inference is required.

The phantom now uses ten joint settings with three independent 200 × 160 scans per setting. It preserves fractional transit, slice interpolation, storage and downstream release, packet motion, spin attenuation, partial volume, nuisance, impulses and censoring. With only 1.5% parcel-specific innovation variance, the shared factors constrain what can occur during an outage. Half of the library has an additional coherent signed spatial mode. The two spectra make raw covariance matching sensitive to fluctuations in the few events of a block. Change measures squared edge changes before averaging by ordered network pair. That preserves opposing changes within a network. The former network-mean metric had unstable margins in preliminary cross-seed testing.

A preliminary uniform-spectrum design rejected B’s solver but the two-pass feedback control passed 98/98. This motivated the heterogeneous library. The preliminary receipt is in r3/uniform/feedback.

The solution fits the coupled nonlinear readout with robust, preconditioned linearized updates. It screens both orientations using regularized spatial projections and scores ordered pairs by Gaussian evidence with uncertainty. Selected precision matrices inform subsequent signal updates. Centered carry profiles propagate spatial covariances to repeat FC, and uncertainty adjusts subject Gram matrices. No hidden draws, script outputs or targets enter the solution.

## Docker receipts

The image uses the authorized ARM64 CPU base and inherited root. Each run uses two CPUs, a 3 GiB outer cap and no networking. The scorer samples anonymous plus shared memory every 0.2 s with RSS fallback. The 1.75 GiB inner cap is stricter than the Harbor allocation. Durations include the verifier and exclude solution installation and miniature smoke. These are direct Docker runs. Prior Harbor receipts do not certify the new task.

| Run | Reward | Pass | Fail | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|''']
for n,d in runs.items():
 lines.append(f"| {n} | {rewards[n]} | {d['counts']['pass']} | {d['counts']['fail']} | {d['seconds']:.3f} | {d['peak_bytes']} |")
lines.append('''
Nop and the standalone archive hit the original dictionary versus tensor mismatch. Static fits weighted parcel regressions and uses a fixed cohort mean. Strong is B’s unmodified 160-iteration bounded L-BFGS-B autodiff fit with Student residuals, motion and vascular priors, posterior second-moment matching, carry propagation and 6% shrinkage. The two Python files are byte-identical under b-controls/blind2/strong and a-controls/strong_competent_baseline. Feedback adds a second 160-iteration bounded fit using the inferred block precision matrices. The early-stop rule records only proven failures with unobserved scan errors set to zero. A blank failure list means no proven miss. Strong fails in all ten regimes, with multiple axes in seven. Feedback fails in five regimes, with multiple axes in four.

| Regime | Strong missed axes | Feedback missed axes |
|---|---|---|''')
for row,axes in misses('strong').items():lines.append(f"| {row} | {', '.join(axes)} | {', '.join(misses('feedback')[row])} |")
lines.append('''
## Margin audit

The first freeze produced 14.81% on R06 Change on a separate stream, below the required margin. That entire stream joined calibration. Every ceiling now uses the mean of three calibration suite errors divided by 0.795 and rounded to six decimals. The independent stress seed was generated after the freeze. All draws are included. The recalculated calibration margins span 17.134% to 23.437%. The stress runs use the identical verifier with only the first random stream key replaced. Each number below is 100 × (1 − error / limit), computed before rounding. Both complete result case lists agree exactly between repetitions of the corresponding suite. An independent reduction of the scan vectors agrees within 1e−14.

| Suite and row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|''')
for n in ('dev1','stress1'):
 v=margins(n)
 for i in range(11):
  lines.append('| '+n+' '+scored(n)[6*i]['family']+' | '+' | '.join(f'{x:.3f}%' for x in v[6*i:6*i+6])+' |')
worst=max(runs[n]['seconds'] for n in names[:4])
peak=max(runs[n]['peak_bytes'] for n in names[:4])
lines.append(f'''
All four runs pass 30 scan checks, exact replay, 66 ceilings and completion. Binary invariants require 100% success with zero permitted failures. Peak oracle memory leaves {100*(1-peak/1879048192):.2f}% of the inner budget. The slowest oracle leaves {570/worst:.2f}× inner and {600/worst:.2f}× outer time coverage. Resource limits are guards and have no ranking weight.

## Reproduction

Run audit_r3.py to regenerate the public handoff and r3-freeze.sha256. Build the environment under bmebench-a-{a.name}:dev. Run verify-r3.sh with kind oracle, stream dev or {(out/'seed').read_text().strip()}, and a fresh result directory name. Substitute the appropriate a-controls directory name for a control. Final receipts are in r3/final. The three calibration runs in r3/balanced supply raw errors only. Earlier pilot records are superseded. Report generation checks both reductions, repeats, margins and all rewards. No public archive, external origin or private machine identifier is included in the task.
''')
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['temporal and network expert echo calibration','coupled motion, vascular storage and spin history','paired recruitment and carry','temporal Pearson FC and matched cohort refinement'],wrong_controls_failed=5,strong_baseline_failed_regimes=sum(bool(v) for v in misses("strong").values()),strong_baseline_multi_axis_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
