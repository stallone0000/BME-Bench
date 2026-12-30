from pathlib import Path
import json
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(path):
    return json.loads(path.read_text())
def native(name):
    return read(next((jobs/(a.name+'-'+name)).glob('*/verifier/results.json')))
j=native('oracle')
names=['nop','standalone-bypass','static','strong-competent-baseline']
controls=[read(b/name/'log/results.json') for name in names]
s=controls[-1]
def pooled(j):
    return next(c for c in j['cases'] if c['name']=='pooled')['errors']
def worst(j):
    return {key:max(f['errors'][key] for f in j['families'].values()) for key in pooled(j)}
def cap(j):
    return {k:max(c['max_center'][i] for c in j['cases'] if 'max_center' in c) for i,k in enumerate(['hr','rr','sat'])}
report="""# Independent verification of optical vital-sign recovery

**Needs Role A repair.** The native oracle failed 8 of 75 checks. Four pooled errors, four regime decisions and three individual records failed. The regime decisions include their center checks. Require a revised estimator or an explicit revision to the published acquisition and scoring contract before promotion. Keep the fixed seeds and include both low perfusion and high read noise in the repair evaluation.

## Public review and blind design

All nine public hashes matched the handoff. Manual review found no identifying metadata, local paths or external URLs. The image inherits root from the authorized physics-robotics arm64 base. The published ending-frame clock increments resolve the phase convention. No remaining scoring tie-break was needed. Evaluation is offline and CPU-only. No causal or malformed-input requirements apply to these finite, complete records.

The previous tests were moved aside unread. The four new files were hashed in b-controls/frozen.sha256 before oracle access. The post-freeze upstream comparison confirmed the low-rank expert computation and gated bank. The verifier checks source hashes, observes the driver, query, bank, three gates and three experts, checks the calibrated observation against the independently synthesized input, then observes recovery and measurement. Nonzero reference channels and queries exercise calibration. A separate process keeps clean targets and scores outside the candidate worker. This checks the integration path within the shared container and does not provide a security boundary against malicious root code.

Each regime has five seeded, permuted grids. The generator integrates both clocks, generates three pulse harmonics, varies envelope, drift and oxygen level, and adds spatial illumination, tinted shading, Gaussian read noise and tracking errors. Before acceptance it checks usable row counts and runs, gain drift, RMS bounds, the minimum singular value after gray and affine projection on every distinct regular mask, and coherent residual power. Crest labels use the clean samples and quadratic refinement. Full scores use the prescribed trims and half-open windows.

The 75 checks comprise 60 record decisions on center maxima, 12 joint regime decisions, pooled accuracy, exact repeatability and memory. Invalid returns or execution errors stop evaluation with a failure. The shell initializes failure evidence before starting the 570-second timeout. Fresh temporary files are removed on exit. Memory uses the main container cgroup peak, which can include earlier activity in that container. No GPU is allocated.

## Native Harbor 0.28.0 results

| Agent | Reward | Pass | Fail | Harbor verify seconds | Trial seconds | Exceptions |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 67 | 8 | 10.512476 | 24.013538 | 0 |
| nop | 0.0 | 0 | 1 | 4.623458 | 17.817371 | 0 |

The 600-second timeout allows 57.08 times the oracle verification interval. Peak memory was 454,971,392 bytes, below 3 GiB. Exact repetition passed. The independent offline replay in b-controls/audit_frozen.py removed the raw nuisance channels and used the supplied torch loss plus separately calculated directional distances and track errors. All 60 records agreed with Harbor to within 1.1e-12 absolute error. This rules out calibration inversion and score arithmetic as explanations for the failures.

## Quantitative margins

Headroom is 100 × (limit − observed) / limit. Negative values exceed the maximum. The required minimum is 15%. Values below are for display only. The full precision native evidence is under synth/b-verify-jobs in the task's oracle and nop job directories.

| Scope | Axis | Limit | Oracle | Headroom | Strong control |
|---|---|---:|---:|---:|---:|
"""
for scope,fn,limits in [('Pooled',pooled,[.00076,.047,1.48,.042,.085,.47]),('Worst mean',worst,[.00128,.058,2.6,.057,.095,.7]),('Worst center',cap,[.26,.58,2.16])]:
    for (axis,x),limit in zip(fn(j).items(),limits):
        report+=f'| {scope} | {axis} | {limit} | {x:.10g} | {100*(1-x/limit):.2f}% | {fn(s)[axis]:.10g} |\n'
report+="""
## Oracle regimes

| Regime | Wave | Optical | Crest ms | HR | RR | Saturation | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
"""
for name,f in j['families'].items():
    report+='| '+name+' | '+' | '.join(f'{v:.8g}' for v in f['errors'].values())+' | '+('Pass' if f['passed'] else 'Fail')+' |\n'
report+="""
Slow pulse record 1 missed saturation by 2.278944 points. Read noise records 0 and 2 missed HR by 0.271970 and 0.263000 bpm. Record 2 also missed saturation by 2.353376 points. Record numbers start at zero. The worst regime means for all six axes occurred under read noise.

## Private discrimination controls

| Control | Reward | Pass | Fail | Total | Failed regimes |
|---|---:|---:|---:|---:|---:|
"""
for name,c in zip(names,controls):
    counts=c['counts']
    failed=sum(not f['passed'] for f in c['families'].values()) if c['families'] else 'Stopped'
    report+=f"| {name} | 0.0 | {counts['pass']} | {counts['fail']} | {counts['total']} | {failed} |\n"
report+="""
The starter raises at recovery. The compilable standalone median estimator replaces the driver and fails source integrity. Static reconstruction projects out each affine color field independently and applies a fixed bandpass. The strong control uses orthogonal color contrasts, nine robust spatial fits with local reliability, interpolation across dropouts, spectral carrier tracking, three-harmonic demodulation, fractional peaks, a cubic cardiac clock, joint modulation spectra and calibrated saturation. It passed pooled breathing and saturation, failed four other pooled axes, and completed the repeat and memory checks.

The control builder, Docker runner and individual log directories are under b-controls. The supplied task contained no identified earlier-round winning submission. The earlier phase convention report concerned contract repair.
"""
(a/'B-REPORT.md').write_text(report)
status={'status':'needs_a_repair','task_id':a.name,'defects':[
'Native Harbor oracle reward 0.0 with 67/75 passing. Pooled waveform 0.0010286118712990455 > 0.00076, optical 0.04710294865645476 > 0.047, crest 1.6886253581508914 > 1.48 ms, HR 0.04593695625063838 > 0.042 bpm.',
'Failed regimes are slow_pulse, low_perfusion, read_noise and combined. Maximum center HR error 0.2719699200679173 > 0.26 and saturation error 2.353375697056677 > 2.16.',
'Required 15% oracle headroom missing on multiple pooled, regime and center limits. See B-REPORT.md for margins.']}
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
