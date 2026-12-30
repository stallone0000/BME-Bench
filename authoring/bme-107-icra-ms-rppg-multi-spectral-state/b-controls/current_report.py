from pathlib import Path
import json
from datetime import datetime
base=Path(__file__).resolve().parent
a=base.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def load(f): return json.loads(f.read_text())
lines=[]
def write(s): lines.append(s)
write("""# Blind verification of the dual-camera monitor

**Return to Role A.** The reference implementation failed 11 regime limits across glare and combined corruption. All pooled means passed. The NIR outage also left less than 15% margin on both rate measures. No workloads, thresholds or scoring rules were changed after unblinding.

## Public audit and design

The ten public hashes match the handoff. Text and printable binary checks found no identifying provenance or infrastructure strings. The license links to its generic license site. The specified ARM64 neuro-signal image inherits root. The calibrated CPU dual-stream reader executes differential normalization, 3-D convolutions, spectral fusion and bidirectional state scans. The response is scored directly. The contract permits rate estimation from the pulse alone. It specifies offline data and no malformed dictionary behavior, so tests cover missing observations and malformed returns without imposing causality or extra input rules.

The prior tests were moved unopened to previous.kgCAVL/tests. The new suite was hashed in b-controls/frozen.sha256 before solution access. Each regime uses three independent NumPy draws keyed by 948712, regime index and replicate. The generator integrates two sub-0.45 Hz rate oscillations and a trend, applies zero-mean transit delays, shared respiratory and regional gains, and two weaker harmonics. Separate normalized shutters act on density. In-band lighting, heteroscedastic noise, moving highlights and impulsive errors precede masking. Gaps include entire beds and frames. The table below lists all regimes.

The scorer validates ASTs, scan bytes and calibration digest, then starts a persistent isolated Python worker. It supplies fresh measurements and independently recomputes both responses with stock code. It checks typed arrays, finite bounds, variance, preserved inputs and instrument state, and exact nonconsecutive replay. The 151 checks comprise 48 clip validations, 96 regime limits, six pooled limits and one execution and integrity gate. Unreached checks fail. Each clip has equal weight. One failure vetoes reward. A process group monitor samples worker and child proportional memory at 100 ms intervals against 3 GiB. This excludes the trusted scorer and can miss brief spikes. Shared root in the main container limits isolation against deliberate tampering.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verifier seconds | Exceptions | Worker peak KiB |
|---|---:|---:|---:|---:|---:|---:|""")
for name in ('oracle','nop'):
    path=next((jobs/(a.name+'-'+name)).glob('*/result.json'))
    meta=load(path)
    d=load(path.parent/'verifier/results.json')
    ts=meta['verifier']
    sec=(datetime.fromisoformat(ts['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(ts['started_at'].replace('Z','+00:00'))).total_seconds()
    reward=(path.parent/'verifier/reward.txt').read_text().strip()
    assert float(reward)==meta['verifier_result']['rewards']['reward'] and meta['exception_info'] is None
    write(f"| {name} | {reward} | {d['counts']['pass']} | {d['counts']['fail']} | {sec:.6f} | 0 | {d['peak_worker_kib']} |")
    if name=='oracle': ref=d['families']; runtime=sec
write(f"""
The 600 s timeout covers {600/runtime:.2f} times oracle verification. Native logs are under synth/b-verify-jobs with the task ID and agent suffix. Run b-controls/native.sh from the repository root to reproduce both jobs.

## Oracle errors

Each column reports a mean over three clips or the full pool. The two rate columns use bpm. The verifier compares unrounded values.

| Regime | Pulse | Increment | Contrast | Response | Rate | Change |
|---|---:|---:|---:|---:|---:|---:|""")
for k,f in ref.items():
    write('| '+k+' | '+' | '.join(f"{v['value']:.10g}" if v['passed'] else f"**{v['value']:.10g}**" for v in f.values())+' |')
write("""
Margin is 100 × (1 − mean error / ceiling). The largest regime mean gives the minimum regime margin on each axis.

| Axis | Pooled limit | Pooled margin | Worst regime | Regime limit | Minimum margin |
|---|---:|---:|---|---:|---:|""")
for axis,p in ref['pooled'].items():
    k=max(list(ref)[:-1],key=lambda k:ref[k][axis]['value'])
    v=ref[k][axis]
    write(f"| {axis} | {p['limit']} | {100*(1-p['value']/p['limit']):.2f}% | {k} | {v['limit']} | {100*(1-v['value']/v['limit']):.2f}% |")
write("""
## Private controls

Run bash b-controls/replay.sh nop standalone-bypass naive strong-competent-baseline cubic polynomial from this authoring directory. The archived classical implementation uses robust camera regression, inverse-variance shutter fusion, third differences and local harmonic chirps. Cubic adds phase curvature and spline interpolation. Polynomial uses a global degree-12 Legendre phase and profiles smooth harmonic envelopes across all beds. The naive estimator uses green medians and a constant rate. The standalone spectral reader violates the protected AST. The untouched starter fails pulse variance.

| Control | Reward | Pass | Fail | Regimes missing limits | Pooled rate | Pooled change |
|---|---:|---:|---:|---:|---:|---:|""")
for name in ('nop','standalone-bypass','naive','strong-competent-baseline','cubic','polynomial','warm'):
    folder=base/'current'/name
    d=load(folder/'results.json')
    assert d['families']
    f=d['families']
    reward=(folder/'reward.txt').read_text().strip()
    n=sum(any(not v['passed'] for v in g.values()) for k,g in f.items() if k!='pooled')
    rates=' | '.join(f"{f['pooled'][k]['value']:.10g}" if f['pooled'][k]['value'] is not None else 'unreached' for k in ('rate','change'))
    if name=='warm':
        write("""
## Post-freeze diagnostic

A separate disposable container ran b-controls/diagnostic.sh with five initial Huber reweighting steps before the reference spatial rejection rule. This diagnostic leaves the submitted solution and verifier untouched and does not count as a native oracle result.
""")
        print(d['counts'],[(k,max(v['value']/v['limit'] for v in g.values())) for k,g in f.items()])
        write(f"Diagnostic reward {reward} with {d['counts']['pass']}/151 checks passing. The highest fraction of a ceiling across all 102 means was {max(v['value']/v['limit'] for g in f.values() for v in g.values()):.4%}.")
    else:
        assert reward=='0.0'
        write(f"| {name} | {reward} | {d['counts']['pass']} | {d['counts']['fail']} | {n if not d['failure'] else 'unreached'} | {rates} |")
defects=[]
for k,g in ref.items():
    issues=[f"{axis} {v['value']:.12g} / {v['limit']} ({100*(1-v['value']/v['limit']):.2f}% margin)" for axis,v in g.items() if v['value']>.85*v['limit']]
    if issues: defects.append(f"Oracle {k} below required 15% headroom (error / ceiling) — "+', '.join(issues))
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
