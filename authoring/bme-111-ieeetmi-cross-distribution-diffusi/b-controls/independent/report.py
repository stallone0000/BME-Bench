from pathlib import Path
import json
from datetime import datetime
d=Path(__file__).resolve().parent
a=d.parents[1]
names='oracle repeat nop standalone-bypass static strong r0_winner prior_winner malformed'.split()
def read(name):
    p=d/name/'logs/verifier'
    r=json.loads((p/'results.json').read_text())
    r['reward']=float((p/'reward.txt').read_text())
    assert r['reward']==0 and r['counts']['fail']>0 and 'seconds' in r
    return r
data={n:read(n) for n in names}
assert data['oracle']['cases']==data['repeat']['cases']
print("""# Role B independent verification

**Return to Role A.** Native Harbor scored the oracle 0.0. Exam 5 exceeded both the attenuation and section maxima. Pooled projection passed with only 11.851% margin. The independent repeat reproduced all 355 case records exactly. The original limits, seeds and test code remain frozen.

## Native Harbor 0.28.0 on ARM64

| Agent | Reward file | Exceptions | Harbor verifier seconds | Inner seconds | Peak sampled bytes | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|""")
for n in ('oracle','nop'):
    t=json.loads((d/n/'trial.json').read_text())
    r=data[n]
    assert t['exception_info'] is None and t['verifier_result']['rewards']['reward']==r['reward']
    start,end=[datetime.fromisoformat(t['verifier'][key].replace('Z','+00:00')) for key in ['started_at','finished_at']]
    dt=(end-start).total_seconds()
    print(f"| {n} | {r['reward']} | 0 | {dt} | {r['seconds']:.6f} | {r['peak_bytes']} | {600/dt:.2f}× |")
print("""
Both runs used the main Docker container. Trial receipts and verifier outputs are in b-controls/independent beneath each agent name. Jobs are in synth/b-verify-jobs with task ID plus -oracle or -nop. Previous jobs were moved aside before running. The 600 s timeout clears the fourfold requirement. The public CPU instructions and zero GPU allocation govern despite the imaging-gpu image tag.

## Counterexample and repair targets

Use tests/scans.py exam(5), seed 843727, 64×64, 95 bins, 39 then 31 views per section, h = 0.21, weights (0.14, 0.16), retention (0.63, 0.97). Score the two epochs in order with the original oracle. The terminal post-prior residual peaks at zero-based (section 0, row 41, column 34) in both epochs, +0.020151617260261157 then +0.02022075864820061. This persistent error largely cancels in the temporal difference. The stage 3 latent support misses no tissue above 0.16. See diagnose.py and diagnose.log for the stage trace. Investigate baseline boundary recovery under high persistence and blur, then verify full-grid projection fidelity across the entire panel.

For 15% margin at unchanged ceilings, target worst attenuation ≤ 0.000867, worst section ≤ 0.0006375 and pooled projection ≤ 0.0060775. Recheck all axes after repair. Margin is 100 × (1 − measured / ceiling). Maxima below are taken independently over all 12 exams since each regime has the same ceiling.

| Metric | Statistic | Oracle | Strong | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|""")
axes=['attenuation','temporal','section','calibration','projection']
def metric(n,axis,stat):
    rows=[c for c in data[n]['cases'] if 'value' in c and c['name'].split('/')[-1]==axis]
    if stat=='maximum':
        return max(rows[:-1],key=lambda c:c['value'])
    return rows[-1] if stat=='pooled' else rows[5]
for axis in axes:
    for stat in ('pooled','maximum','exam 5'):
        x,y=[metric(n,axis,stat) for n in ('oracle','strong')]
        print(f"| {axis} | {stat} | {x['value']} | {y['value']} | {x['limit']} | {100*(1-x['value']/x['limit']):.4f}% |")
print("""
## Discrimination

| Run | Passed | Failed | Total | Reward | Failed families |
|---|---:|---:|---:|---:|---|""")
for n,r in data.items():
    c=r['counts']
    print(f"| {n} | {c['pass']} | {c['fail']} | {c['total']} | {r['reward']} | {', '.join(f for f,v in r['families'].items() if not v)} |")
print("""
The private controls reuse independently authored B recheck modules. Standalone emits a constant masked field and zero probes. Static performs normalized iterative backprojection with fixed encoder calibration. Strong uses bounded L-BFGS-B with analytic gradients through spectral conversion and causal convolution, robust residuals, joint drift and offset fitting, latent total variation, reference and flat penalties and prior feedback. The unmodified Round 0 winner matches both archived modules byte for byte. The additional prior_winner is the earlier private strategy. Round 0 is the latest competition win identified in the available archive. The NaN control fails immediately when the worker rejects its guidance scalar.

## Independence and coverage

Only public material informed the design. The old tests were moved intact to b-controls/previous.zOVdDh before writing the new tests. The freeze manifest is b-controls/frozen.sha256. Public handoff hashes matched. No source citations, private identifiers, internal paths or mirrors were found in public content. The authorized imaging base inherits root. The supplied FlowNet and ICPlan implement upstream guided inference and velocity conversion. A separate controller loads digest-checked code and weights, calls the sampler 96 times and scores only the committed prior outputs. A submission can implement its own numerical solver as the contract allows. It cannot choose to skip the controller's prior.

Four contract regimes each contain three distinct acquisition conditions. Spectral and fluence variation, high retention, clustered loss of complete views plus scattered dropout, and sparse contrast views combine with clipped drift, saturated signed channel bias, impulse contamination, thin tissue boundaries, focal enhancement and unilateral washout. The generator enforces ordinary coverage and the derivative norm for every unlocked view. The independent matrix and recursive filter audit across 24 epochs found maximum absolute readout disagreement 3.56e−14 or less and dot-product residual below 5.92e−12.

A full run checks one dependency manifest, 96 stage bounds, 96 forward and 96 transpose probes, 60 exam ceilings, five pooled ceilings and one clean exit. Every check is mandatory. The worker receives only the current epoch through binary pipes, runs unprivileged and starts from copied modules. True and submitted histories evolve separately. The monitor samples container RSS at about 100 ms, kills the process group on excess memory or the 585 s cutoff and defaults to zero on failure. The 3 GiB limit is 3221225472 bytes.

## Reproduction

From the benchmark root, run the following in Bash after setting id to the task directory name. The repeat directory contains the installed oracle snapshot. The diagnostic runs the failing examination and a neighboring control. The native runs use the task solution directly.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
d=$PWD/authoring/$id/b-controls/independent
t=$PWD/tasks/$id
(cd "$t/tests" && sha256sum -c "$d/../frozen.sha256")
docker build -t bmebench-b-$id:verify "$t/environment"
bash "$d/run.sh" repeat strong r0_winner prior_winner standalone-bypass static malformed
docker run --rm --network none --cpus 2 -v "$d:/d:ro" -v "$t/tests:/tests:ro" bmebench-b-$id:verify python3 /d/diagnose.py
docker rmi -f bmebench-b-$id:verify || true
bash "$d/native.sh"
```
""")
print("""## Regime maxima

Each row reports unrounded worst-case measurements within the indicated three-exam group. The strong baseline passed every operator and protocol check but failed 53 quality checks, including all five pooled metrics.

| Regime | Axis | Oracle | Strong | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|""")
for family in ('spectrum','persistence','dropout','sparse'):
    for axis in axes:
        x,y=[max((c for c in data[n]['cases'] if c['family']==family and c['name'].endswith('/'+axis)),key=lambda c:c['value']) for n in ('oracle','strong')]
        print(f"| {family} | {axis} | {x['value']} | {y['value']} | {x['limit']} | {100*(1-x['value']/x['limit']):.4f}% |")
