from pathlib import Path
import json,hashlib,subprocess,sys
from verify2 import a,t,controls,base,axes,load,check_original,check
from datetime import datetime,timezone
def value(name):
    return load(base/name)
def score(name):
    return float((base/name/'reward.txt').read_text())
def acc(name):
    return [r['detail'] for r in value(name)['cases'][-25:]]
def worst(name):
    return [100*(1-r['value']/r['ceiling']) for r in acc(name)]
def elapsed(name):
    return value(name)['summary']['verifier_sec']
def det(name):
    return [r['detail'] for r in value(name)['cases'] if r['family']=='biomechanical_and_output_safety']
def get(name,key):
    return next(r['detail'] for r in value(name)['cases'] if r['name']==key)
def failed(name):
    v=worst(name)
    return [sum(m<0 for m in v[k:k+5]) for k in range(0,25,5)]
def fmt(x):
    return f'{x:.8g}'
names=['dev1','dev2','fresh1','fresh2']
seed=(a/'holdout2.seed').read_text().strip()
summ=[value(n)['summary'] for n in names]
hm=sum([worst(n) for n in names],[])
dt=sum([det(n) for n in names],[])
counts=[value(n)['counts']['pass'] for n in names]
slow=max(elapsed(n) for n in names)
worker=max(s['worker_wall_sec'] for s in summ)
rss=max(s['peak_rss_mib'] for s in summ)
assert min(counts)==86 and min(hm)>=15 and max(hm)<=24 and slow<=300 and worker<=285
assert all(score(n)==0 and min(failed(n))>0 for n in controls)
status=json.loads((base/'previous-status.json').read_text())
for key in ('concurrent_validation',):status.pop(key,None)
status.update(status='ready_for_b',round=2,real_system_mechanisms=[
    'Native anisotropic myocardial Gaussian sum and 13 independent pullbacks',
    'Regional activation delay, viscoelastic shape, spin mass and continuous closed-cycle determinant bounds',
    'Two-pool longitudinal exchange with covariance-dependent saturation and transmit error',
    'Line-interleaved exposure, paired-slice leakage, gain jumps, ghosts and partial data'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
    oracle_runs={n:score(n) for n in names}, controls={n:score(n) for n in controls},
    original_replay=score('original'),binding_margin_pct=[min(hm),max(hm)],
    slowest_paired_run_seconds=slow,runtime_factor=1200/slow,worker_runtime_factor=1140/worker,
    validation_seed=int(seed),validation_scope='Paired scanner histories, ghost and impulse realizations on a fixed panel of reference objects and thermal noise fields',
    evidence='runs/r2',graded_sequences=24,regimes=4,check_count=86,continuous_ceilings=25,
    independent_panel_reward=score('population'),
    additional_runs={n:dict(reward=score(n),margin_pct=[min(worst(n)),max(worst(n))],runtime_sec=elapsed(n)) for n in ('population','population2','transfer','transfer2')},
    minimum_runtime_factor_all_oracle_runs=1200/max(elapsed(n) for n in names+['population','population2','transfer','transfer2']),
    transfer_seeds=json.loads((base/'transfer/roots.json').read_text()),
    independent_panel_seeds=json.loads((base/'population/roots.json').read_text()),
    limitation='The extra fully resampled cohort scored 1.0 but some regime-specific margins were outside 15–24%. See A-REPORT.md.')
report=f'''# Round 2 engineering report

## Task and provenance

One offline CPU inverse problem on the ARM64 imaging base. I read the previous B report before editing. The previous B and C reports and statuses are historical. Only the current task and PUBLIC-HANDOFF.md describe the public interface. See PROVENANCE.md for the pinned release, paper and attribution boundary. The protocol is a synthetic scanner stress test, with no clinical validation claim or live Round 2 solver trial.

The ported volumetric traversal, independent precision derivatives, normalized ED control field and full 3D Gaussian covariance remain in the fit and in the audit. Round 2 retains the supplied render and backward ABI and fit signature. The task uses seven frames, 120 myocardial packets in five rings and two transmural layers, 18 controls and a 12 × 32 × 32 grid. The smaller grid makes room for the coupled scanner physics and high-precision optimization within the two-CPU budget. A shape relaxation state shares delayed activation with displacement. The two-pool preparation step acts on the entire deformed Gaussian. Pulse errors propagate through longitudinal exchange even when planes are absent. Distinct time kernels feed the even and odd row frequencies. Gain, paired-slice leakage, ghosting, spikes and missing data follow in that order.

The determinant certificate checks cubic extrema along every segment at every material center including closure. This is a local volume guard on the specified paths. It makes no global injectivity claim. Isochoric intrinsic shape and 1/J density conserve the full Gaussian spin integral before finite support clipping. Five unweighted pooled limits and twenty independent protocol limits apply simultaneously. Q measures the masked energy of the complete known line and slice response. The limits apply to raw measured errors with no baseline subtraction or error floor.

## Round 1 replay

The trial in HARBOR-SOL62M-R1.json had no final workspace export. The replay under a-controls/r1_winner uses both initial writes, two sed operations at event 82, both patches at event 151, the later patches and the final sed correction. Final file lengths match event 393. Source hashes are in its README and both run directories. The trial used the same code sizes and immutable binding hashes. The original verifier returned **1.0, 86/86** in {elapsed('original'):.3f} s. All case records except the resource timing record reproduced exactly. This includes native errors and all stored accuracy values.

The unchanged solver uses analytic native linearization, full-sequence Gauss–Newton updates, adaptive motion priors and fitted ghost shifts. Its single center-sampled pool and single temporal mix cannot describe the new acquisition. On Round 2 it completed {get('r1_winner','native_handle_used_every_sequence')['sequences_run']} sequences with at least {get('r1_winner','native_handle_used_every_sequence')['min_calls_per_seq']} public native calls per sequence. It failed {sum(failed('r1_winner'))} of 25 accuracy checks. No return-format adapter was used.

## Self-adversarial controls

Each row is a fresh Docker run on the same hidden development panel. Failure counts are in exchange, interleaving, leakage, dropout and pooled order. The last columns are raw pooled errors.

| Control | Reward | Checks passed | Failed axes | Seconds | Tracking | Shape | J | V | Velocity |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for n in controls:
    report+=f"| {n} | {score(n)} | {value(n)['counts']['pass']}/86 | {', '.join(map(str,failed(n)))} | {elapsed(n):.3f} | "+' | '.join(fmt(r['value']) for r in acc(n)[-5:])+' |\n'
report+='''
* The upgraded strong baseline optimizes full frame-wise geometric degrees of freedom with a spatial kernel, acceleration penalty, full analytic acquisition and preparation adjoints, transmit errors, both receive terms, robust ghost identification, fitted amplitudes and impulse rejection. It uses up to 277 iterations. The critical difference is its generic motion regularization in place of a shared activation and mechanical relaxation model.
* The decoupled control fits motion and gain with calibration fixed and unit intrinsic shape. Its center-pulse and single-exposure model is inherited from the previous round.
* The standalone control uses masked, smoothed 3D phase correlation and subvoxel interpolation. Its C++ derivative is repaired, but the estimate never uses the handle.
* The no-op is the untouched build context.

## Reference and execution

The solution fits independent regional onset times, peak motion in physical coordinates, a free translation per frame and two coordinates of a trace-free peak log shape. Its soft anatomical prior separates local wall directions and permits delayed weak sectors. It integrates the shape response and propagates both pools through every pulse. The objective differentiates through visibility, advection, covariance, density, preparation, segmented exposure and coupled receiver terms. It uses half-grid row rolls for the even and odd projections. The generator independently selects Fourier lines. A robust initial fit locates ghosts and rejects spikes before joint refinement. Neither the oracle nor controls read seeds, verifier files or truth arrays.

| Run | Reward | Checks | Verifier s | Worker s | Worker MiB | 1200 s factor | Margin range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
'''
for n in names:
    z=value(n)['summary']
    report+=f"| {n} | {score(n)} | {value(n)['counts']['pass']}/86 | {elapsed(n):.3f} | {z['worker_wall_sec']:.3f} | {z['peak_rss_mib']:.2f} | {1200/elapsed(n):.2f}× | {min(worst(n)):.3f}–{max(worst(n)):.3f}% |\n"
report+=f'''
The smallest worker margin was {1140/worker:.2f}×. Peak worker RSS was {rss:.2f} MiB. Numerical cases including scores, native errors, safety ranges and deterministic repeat checks matched exactly across paired container reruns. The observed closed-path determinant range was [{min(r['j_min'] for r in dt):.7g}, {max(r['j_max'] for r in dt):.7g}]. The maximum intrinsic product error was {max(r['s_prod_err'] for r in dt):.3g}. See runs/r2/differential2.log and audit.log for the analytic gradient, off-grid extrema, mass and response checks.

## Accuracy audit

Headroom is 100 × (1 − value/ceiling), computed before rounding. All 25 comparisons use identical limits in development and paired validation.

| Regime | Axis | Limit | Dev | Dev margin | Fresh | Fresh margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
'''
for i,(dev,fresh) in enumerate(zip(acc('dev1'),acc('fresh1'))):
    label=['Exchange','Interleaving','Leakage','Dropout','Pooled'][i//5]
    report+=f"| {label} | {axes[i%5]} | {fmt(dev['ceiling'])} | {fmt(dev['value'])} | {worst('dev1')[i]:.3f}% | {fmt(fresh['value'])} | {worst('fresh1')[i]:.3f}% |\n"
report+='\n'+(a/'validation2.md').read_text()
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
