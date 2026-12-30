import json
from datetime import datetime
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parents[1]
names=['native-oracle','native-nop','nop','standalone-bypass','naive','strong-competent-baseline','cubic']
runs={n:json.loads((here/n/'results.json').read_text()) for n in names}
def metrics(n):
    return {c['name']:c for c in runs[n]['cases'] if 'value' in c}
oracle=metrics(names[0])
lines=[]
add=lines.append
add("""# Independent verification of the dual-camera pulse monitor

**Return to Role A.** The oracle passed all 96 individual regime limits and four pooled limits. Both pooled rate measures exceeded their ceilings. No workload, seed, threshold or scoring change followed unblinding.

## Public surface and freeze

All ten SHA-256 digests matched PUBLIC-HANDOFF.md. Source inspection and printable-string checks found no identifying paper, project, machine, account or mirror information. The generic license link identifies the license. The Dockerfile inherits the inspected ARM64 neuro-signal base with an empty user setting and retains root. The 376-entry calibration drives the supplied dual-stream neural reader. The task is an offline CPU inverse problem with a real instrument response. No contract ambiguity blocked grading.

The prior verifier was moved unopened to blind-backup/tests. independent-freeze.sha256 records the independent suite before solution access. The parent compares syntax outside the two permitted bodies, verifies scan bytes and calibration digest, then computes both responses through trusted copies of the original normalization, convolution, fusion, frequency and bidirectional scan code. The persistent worker receives measurements and the independently evaluated response through pipes. Only floating arrays with the contracted dimensions, finite ranges and pulse variance qualify. The worker checks input preservation and model state. Three nonconsecutive exact replays probe order dependence. Fresh generation and a separate scorer avoid trusting workspace outputs. This is process separation within the shared Harbor container, not an OS security boundary.

## Hidden measurements and scoring

Each regime has three equally weighted draws with seed 874319 + 101 × regime index + replicate. Each draw integrates a linear rate trend plus two simultaneous sinusoidal modulations analytically, applies mean-zero transit offsets, respiratory gain, regional variation and two weaker harmonics, then simulates separate normalized drifting shutters in log density. Camera-specific illumination has in-band components. Noise varies with time and location. Invalid observations have zero intensity and sigma. The suite exercises missing data and rejects malformed outputs. The contract specifies no behavior for corrupt input dictionaries.

The regimes in index order cover slow flow, fast flow, positive and negative ramps, strong simultaneous modulation, large transit spread, enhanced harmonics, respiratory gain, coherent glare, impulsive errors, NIR outage, visible outage, whole-bed loss, total blackout, broad exposures and combined corruption. The 155 mandatory checks comprise integration, execution including memory, 48 clip checks, three replays, 96 regime means and six pooled means. Unreached checks count as failed and carry a skipped flag. The binary gate requires every check. Sampled combined proportional memory includes the scorer and worker process groups. Short peaks between samples may escape detection.

## Native Harbor 0.28.0

Both jobs used Docker with the task's offline settings. Logs and trial metadata are retained in b-controls/independent/native-*. The table uses Harbor verifier timestamps.

| Agent | Reward | Pass | Fail | Verify seconds | Exceptions | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|""")
for n in names[:2]:
    t=json.loads((here/n/'trial.json').read_text())
    assert t['exception_info'] is None and t['reward_valid']
    start,end=[datetime.fromisoformat(t['verifier'][k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
    sec=(end-start).total_seconds()
    if n==names[0]: runtime=sec
    r=runs[n]
    add(f"| {n[7:]} | {(here/n/'reward.txt').read_text().strip()} | {r['counts']['pass']} | {r['counts']['fail']} | {sec:.6f} | 0 | {r['peak_kib']} |")
add(f"""
The 600 s timeout covers {600/runtime:.2f} times the oracle verifier duration. Both runs returned 0.0. The starter failed the first variance check.

## Continuous headroom

Margin equals 100 × (1 − error / ceiling). The worst regime on each axis bounds all 16 margins. The archived and cubic columns show pooled errors.

| Axis | Oracle pooled | Ceiling | Margin | Worst regime | Error | Ceiling | Margin | Archived | Cubic |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|""")
for axis in ('pulse','increment','contrast','response','rate','change'):
    key='pooled/'+axis
    p=oracle[key]
    w=max((x for k,x in oracle.items() if k.endswith('/'+axis) and k!=key),key=lambda x:x['value'])
    def cells(x): return f"{x['value']:.10g} | {x['limit']} | {1-x['value']/x['limit']:.2%}"
    add(f"| {axis} | {cells(p)} | {w['name'].split('/')[0]} | {cells(w)} | {metrics(names[-2])[key]['value']:.10g} | {metrics('cubic')[key]['value']:.10g} |")
add("""
A separate network-disabled 3 GiB container reran all 48 oracle clips. The audit differentiated common phase numerically with a centered 10 µs step and checked agreement within 0.000001 bpm. It checked offsets, shutter normalization, missingness, intensities and pulse bounds. Direct summation over the 120 residuals and 105 differences of residuals reproduced every rate and change error within 1e-10 bpm. See b-controls/independent/audit.py and audit.log.

## Wrong controls

| Control | Reward | Pass | Fail | Skipped within failures | Failed numerical regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---:|---|""")
for n in names[2:]:
    r=runs[n]
    failed=[k for k,x in metrics(n).items() if not x['pass']]
    pooled=', '.join(k.split('/')[1] for k in failed if k.startswith('pooled/'))
    regimes=len({k.split('/')[0] for k in failed if not k.startswith('pooled/')})
    assert float((here/n/'reward.txt').read_text())==0
    add(f"| {n} | 0.0 | {r['counts']['pass']} | {r['counts']['fail']} | {sum(x.get('skipped',False) for x in r['cases'])} | {regimes if metrics(n) else '—'} | {pooled or '—'} |")
add("""
The bypass replaces the calibrated reader with a standalone spectral estimator and fails the syntax gate. The naive control uses regional green medians and a static rate. The archived winner uses robust spatial regression, inverse-variance shutter inversion, third-difference regularization and local three-harmonic linear chirp fitting. Its classical.py matches the archived strong control byte for byte. The additional cubic control uses a regularized cubic phase, denser windows and spline interpolation with the same optical inversion. Reproduce with `bash b-controls/independent/run.sh nop standalone-bypass naive strong-competent-baseline cubic` from this directory.

## Repair target

Preserve the frozen workloads and improve rate tracking under simultaneous modulation. To retain 15% headroom, pooled rate must reach at most 0.08925 bpm and pooled half-second change at most 0.11985 bpm while retaining all other margins. The native oracle failure prevents release.
""")
(out/'B-REPORT.md').write_text('\n'.join(lines))
defects=[f"Frozen independent Harbor oracle reward 0.0, {k} error {x['value']} bpm exceeds ceiling {x['limit']} bpm. For 15% headroom require at most {x['limit']*.85:.5f} bpm." for k,x in oracle.items() if not x['pass']]
(out/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
