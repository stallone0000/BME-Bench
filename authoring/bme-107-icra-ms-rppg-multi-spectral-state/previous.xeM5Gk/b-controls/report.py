from pathlib import Path
import json,datetime
here=Path(__file__).resolve().parent
a=here.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
def native(agent):
    p,=(jobs/(a.name+'-'+agent)).glob('*/result.json')
    result=read(p)
    assert result['exception_info'] is None
    v=result['verifier']
    ts=datetime.datetime.fromisoformat
    timing=(ts(v['finished_at'])-ts(v['started_at'])).total_seconds()
    folder=p.parent/'verifier'
    return read(folder/'results.json'),timing,(folder/'reward.txt').read_text().strip()
oracle,sec,reward=native('oracle')
nop,nsec,nreward=native('nop')
def metrics(r):
    return {(c['family'],c['name']):c for c in r['cases'] if 'value' in c}
o=metrics(oracle)
strong=read(here/'strong/results.json')
b=metrics(strong)
assert len(b)==len(o)==78 and reward==nreward=='0.0'
def counts(r):
    c=r['counts']
    return f"{c['pass']} | {c['fail']} | {c['total']}"
report=f"""# Role B independent verification

**Needs Role A repair.** The oracle misses seven mandatory limits in two regimes. Both native runs completed with zero Harbor exceptions. All four independent controls earned zero.

## Public audit and independence

The ten SHA-256 values matched the handoff. The public files and printable calibration strings revealed no requested provenance or host identifiers. The license contains a generic license link. The arm64 neuro-signal base has an empty Docker user setting and the Dockerfile inherits root. The reader combines differential normalization, dual 3D convolution streams, cross-modal fusion and bidirectional sequence processing with a real calibration. The contract gives explicit formulas and aggregation rules. No blocking ambiguity was found.

I moved the earlier tests unread to b-original-tests. The independent suite was hashed in b-freeze.sha256 before opening the solution. After a worker exit race in a control, I amended only resource monitoring to count descendant RSS and handle process exits, recorded b-final.sha256 and repeated the runs. The signals, grading formulas and cutoffs stayed frozen.

## Workloads and execution

The 12 rows below each contain three clips seeded by [471133, regime index, clip index]. The imposed phase integrates an affine rate with sinusoidal modulation. Four mean-zero delays shift the waveform. Each region has its own harmonics and varying gain. Separate normalized shutter matrices act before adding camera-specific light, heterogeneous noise, glints and sparse sensor errors in log density. Stressors include slow and fast beats, opposite rate ramps, moving reflections, timing skew, low light, full-frame outages including endpoints, visible fading, infrared noise drift and regional dropout.

The harness checks syntax outside both editable bodies, scan bytes and calibration digest. A persistent unprivileged worker receives fresh arrays and returns fixed-size binary results. A separate trusted process evaluates both responses. Input mutation, instrument state, malformed outputs, finite ranges, regional variance and replay consistency are checked. The contract defines no behavior for malformed input dictionaries, so no invalid scans are scored. Resource checks sample combined RSS every 100 ms, which can miss brief spikes and double-count shared pages. A shell timeout leaves a failing result. Clips count as interface checks. Each of the 78 quantitative checks counts separately. Early failures stop evaluation.

## Harbor 0.28.0 on Docker

| Agent | Reward | Passed | Failed | Total | Verify seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | {reward} | {counts(oracle)} | {sec:.6f} | {oracle['cases'][-1]['peak']} |
| nop | {nreward} | {counts(nop)} | {nsec:.6f} | {nop['cases'][-2]['peak']} |

The 600 s verifier budget is {600/sec:.2f} times the measured oracle duration. Native results are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. The public TOML omits an explicit network policy. No verifier step uses the network. Independent controls and scoring replay ran with Docker networking disabled.

## Independent controls

| Control | Reward | Passed | Failed | Total | Mechanism |
|---|---:|---:|---:|---:|---|
"""
for name,desc in [('nop','Starter pulse has zero variance'),('standalone-bypass','Standalone sinusoid replaces protected loader code'),('static','Regional green medians with fixed 75 bpm'),('strong','Robust camera regressions, regularized shutter inversion and local three-harmonic chirp fitting')]:
    r=read(here/name/'results.json')
    assert float((here/name/'reward.txt').read_text())==0
    report+=f'| {name} | 0.0 | {counts(r)} | {desc} |\n'
report+="""
The strong control failed 11 regimes plus pooled grading. Its sole passing regime was asynchronous. No previous-round winner was supplied. Reproduction scripts and raw results are in b-controls.

## Oracle and strong control

Cells give oracle / strong control. The two rightmost axes use bpm. Values are rounded for display only.

| Regime | Pulse | Increment | Contrast | Response | Rate | Change |
|---|---:|---:|---:|---:|---:|---:|
"""
axes=[k for f,k in o if f=='pooled']
for f in dict.fromkeys(f for f,k in o):
    report+='| '+f+' | '+' | '.join("%.6f / %.6f"%(o[f,k]['value'],b[f,k]['value']) for k in axes)+' |\n'
report+="""
Headroom equals 100 × (1 − error / ceiling). The worst local margin for each axis bounds all twelve regimes.

| Axis | Pooled ceiling | Pooled margin | Worst regime | Local ceiling | Local margin |
|---|---:|---:|---|---:|---:|
"""
def margin(c):
    return 100*(1-c['value']/c['limit'])
for k in axes:
    c=o['pooled',k]
    d=min((v for (f,key),v in o.items() if key==k and f!='pooled'),key=margin)
    report+=f"| {k} | {c['limit']} | {margin(c):.2f}% | {d['family']} | {d['limit']} | {margin(d):.2f}% |\n"
defects=[f"{f} {k} error {c['value']:.10f} exceeds {c['limit']}" for (f,k),c in o.items() if not c['pass']]
assert len(defects)==7
defects+=['Pooled response headroom %.4f%% is below 15%%'%margin(o['pooled','response'])]
report+='\n## Repair findings\n\n'+'\n'.join('- '+d for d in defects)+"""

A separate direct replay recomputed all six errors for each affected clip using an explicit contrast projection and NumPy correlation. All 36 values matched within 1e-10. The reflection moves a radius-four patch across the registered surface. Visible fade triples nominal visible noise near mid-clip. Both perturbations follow the stated model. Role A should improve coherent reflection rejection and response preservation during visible fade, then rerun the frozen suite before promotion.
"""
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
