from pathlib import Path
import json
from datetime import datetime
root=Path(__file__).resolve().parent
a=root.parent.parent
data={}
dur={}
for agent in ('oracle','nop'):
    trial,=(a.parents[1]/'synth/b-verify-jobs'/(a.name+'-'+agent)).glob('*/result.json')
    rec=json.loads(trial.read_text())
    assert rec['exception_info'] is None
    log=trial.parent/'verifier'
    data[agent]=json.loads((log/'results.json').read_text())
    data[agent]['reward']=(log/'reward.txt').read_text().strip()
    v=rec['verifier']
    dur[agent]=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    (root/(agent+'.json')).write_text(json.dumps(data[agent],indent=2))
for name in ('standalone-bypass','static','strong','r0_winner','prior_winner','malformed'):
    data[name]=json.loads((root/name/'results.json').read_text())
    data[name]['reward']=(root/name/'run.log').read_text().splitlines()[-1]
o,s=(data[k]['cases'] for k in ('oracle','strong'))
print("""# Independent paired CT verification

## Disposition

Return for repair. The frozen workload misses the required 15% oracle reserve. Keep the measurements, inputs and binary scoring rules fixed during diagnosis. All values below come from this panel.

## Public preflight and frozen design

Public hashes matched PUBLIC-HANDOFF.md. Text and binary checks found no requested provenance or infrastructure identifiers. The image inherits root from the authorized arm64 imaging base. The contract, instruction, handoff and zero GPU allocation agree on CPU execution. No tie-break or grading ambiguity was found. The archive of pre-existing tests was moved aside unread before implementation. See blind.sha256 for the pre-oracle freeze.

The protected process imports the digest-checked model and path before copying candidate modules. Every stage runs the supplied conditional and shared FlowNet branches and ICPlan conversion on overlapping patches. Its output enters the next stage or final scoring. The child runs the public adapter with a clean home, separate UID, isolated interpreter, read-only code and no access to the private test directory. Only the current epoch is serialized. Both histories replay all pulses in panel order, including missing bins and locked views. The baseline image, bias and estimated reservoirs are committed before generating the contrast input. Fresh normal probes cover the full rectangle at each returned drift. Stage bounds, finiteness, exact support, lock equality, exit, sampled aggregate RSS and the 585 s inner cutoff are mandatory.

The four contract groups each contain three examinations. Distinct physical stresses include alternating spectral extremes, fluctuating flux, fast reset, long persistence, locked views, channel dropout near the coverage bound, signed impulses, clipped encoder readings, angular jitter, sparse contrast rotations, thin boundaries, one-section washout and paired enhancement. Grading combines 12 exam gates, five pooled means, worker exit and execution. A protocol abort records the attempted prefix.

The independent audit in b-controls/frozen-panel/audit.py used direct convolution and a separate state update on all 24 epochs. Maximum absolute replay disagreement was 3.553e-14 and maximum inner-product discrepancy was 2.161e-12 or less. Minimum ordinary fractions were 0.85333 per unlocked view and 0.65384 per channel. Minimum drift information norm was 1485.32 inverse bins or higher.

## Harbor 0.28.0 on Docker

| Agent | Reward | Exceptions | Native verification s | Inner s | Peak RSS bytes | 600 s divided by native time |
|---|---:|---:|---:|---:|---:|---:|""")
for k,t in dur.items():
    row=data[k]['cases'][-1]
    print(f"| {k} | {data[k]['reward']} | 0 | {t} | {row['seconds']} | {row['peak_bytes']} | {600/t:.3f} |")
print("""
## Discrimination

| Submission | Passed | Failed | Total | Reward | Failed families |
|---|---:|---:|---:|---:|---|""")
for k,d in data.items():
    c=d['counts']
    fail=', '.join(n for n,v in d['families'].items() if not v)
    print(f"| {k} | {c['pass']} | {c['fail']} | {c['total']} | {d['reward']} | {fail} |")
print("""
The private controls reuse independently authored Role B implementations. Standalone emits a masked constant with zero probes. Static iterates normalized backprojection at fixed encoder calibration. Strong jointly fits latent material, unlocked drifts and offsets with bounded L-BFGS-B, robust noise weighting, causal convolution and its transpose, spatial and section TV, temporal and offset penalties and prior feedback. On exam 3, 24 directional finite differences across material, drift and bias in both epochs agreed with the strong solver gradient within 2.10e-7 after normalization by max(1, absolute numerical derivative). See check_gradient.py and gradient.log. The Round 0 winner matches both archived source hashes. The earlier private strategy and invalid NaN guidance provide additional checks.

## Exact SLA comparisons

Headroom equals 100 times one minus the oracle value divided by the ceiling. Maximum rows list the corresponding zero-based exam independently for each solver.

| Axis | Statistic | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|""")
names=list(o[0]['metrics'])
for j,(n,cap) in enumerate(zip(names,[.001020,.000259,.000510,.001650,.008250])):
    for stat in ['mean','maximum']:
        def val(c):
            if stat=='mean':
                return c[13+j]['value'],''
            v,i=max((z['metrics'][n],i) for i,z in enumerate(c[:12]))
            return v,f' ({i})'
        x,ix=val(o)
        y,iy=val(s)
        lim=o[13+j]['ceiling'] if stat=='mean' else cap
        print(f'| {n} | {stat} | {x}{ix} | {y}{iy} | {lim} | {100*(1-x/lim):.4f}% |')
print("""
## Counterexamples by examination

| Exam | Regime | Attenuation | Temporal | Section | Calibration | Projection |
|---|---|---:|---:|---:|---:|---:|""")
for c in o[:12]:
    print('|',c['name'],'|',c['family'],'|',' | '.join(map(str,c['metrics'].values())),'|')
print("""
## Reproduction

Run from the benchmark root. The native runner archives any previous matching job directories. Control sources and raw logs live next to the report generator. Native trial records are under synth/b-verify-jobs with the task ID and agent suffix.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
d=authoring/$id/b-controls/frozen-panel
(cd tasks/$id/tests && sha256sum -c ../../../authoring/$id/blind.sha256)
bash "$d/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$d/run.sh" strong standalone-bypass static r0_winner prior_winner malformed
docker run --rm --network none -v "$PWD/$d:/control:ro" -v "$PWD/tasks/$id/tests:/tests:ro" -e PYTHONPATH=/tests:/workspace bmebench-b-$id:verify python3 /control/audit.py
docker rmi -f bmebench-b-$id:verify || true
```""")
print("""
## Repair targets

At the current ceilings the oracle needs pooled section RMS at most 0.00035955, every exam section RMS at most 0.00043350 and every calibration RMS at most 0.00140250. Exam 3 uses seed 741374, N=48, B=81, 38/25 views, h=0.10, a zero fast decay and 0.97 slow decay with 0.30 total memory weight. Exam 10 uses seed 745371, N=56, B=95, 38/23 views, h=0.17 and angular jitter up to 0.39 view spacings. These two cases isolate the largest section and calibration errors. Run the entire panel to verify the pooled section repair and check for tradeoffs.

| Regime | Axis | Oracle maximum | Strong maximum | Ceiling |
|---|---|---:|---:|---:|""")
for i in range(0,12,3):
    for n,cap in zip(names,[.001020,.000259,.000510,.001650,.008250]):
        def top(rows):
            return max(e['metrics'][n] for e in rows[i:i+3])
        print(f"| {o[i]['family']} | {n} | {top(o)} | {top(s)} | {cap} |")
print()
for k in ('oracle','strong','r0_winner'):
    rows=data[k]['cases'][:12]
    print(f"The {k} maximum absolute probe error was {max(max(c['probes']) for c in rows)} against 1e-7.\n")
