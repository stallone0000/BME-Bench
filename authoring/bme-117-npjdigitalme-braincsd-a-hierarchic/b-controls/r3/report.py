import datetime as dt
import json
import math
from pathlib import Path

b=Path(__file__).resolve().parent
a=b.parents[1]
root=a.parents[1]
task=a.name
read=lambda f:json.loads(f.read_text())
out=[]
def line(s=''):
    out.append(s)

line("""# Round 3 independent verification

The oracle passes. The two-pass solver misses cohort recovery in R03 and R08 even with zero error assigned to all remaining scans. The unchanged Round 2 winner fails 45 bounds.

## Blind review and design

All nine handoff hashes matched. The public text and filenames contained no publication, origin, host, username, mirror or private path identifiers. The ARM64 neuro-signal image inherits root. The contract defines all window boundaries, targets, reductions and comparisons. No ambiguous tie or missing rule was found.

The previous tests were moved aside unread. B-FREEZE.sha256 records the replacement suite before solution inspection. Both fixed expert forward methods match the upstream Network/FC_SC_gen Python syntax trees. The locked scanner performs the three-echo calibration and network correction on every scan. The grader checks calibration against the simulator and keeps targets in the scoring process. The candidate process receives only the masked calibrated signal and scan fields over a socket. It checks input snapshots, ordered method execution and the PyTorch refinement class. Results return as fixed-size numeric buffers. The shared root container does not provide security isolation against hostile root code.

The independent simulator uses one private stream per scan, in replicate-major order. It checks paired rotation energy, per-frame vascular conservation and nonnegative normalized mixing. Each subject shares a schedule with 24 independently centered repeat runs. R01 combines short gaps and low noise, R02 six-frame gaps and storage, R03 high noise and persistence, R04 frequent spikes, R05 long transit and persistent motion, R06 high carry and tone persistence, R07 long gaps and maximum saturation, R08 maximum movement noise and impulse rate, R09 strong diversion and R10 six-frame gaps with high partial volume. All rows include endpoint loss, whole-frame censoring, network outages and evolving hidden states.

Thirty scan checks cover shapes, finite float64 values, amplitude, basis projection, Pearson consistency, PSD, symmetry, diagonal and range. Six inclusive limits per row plus six pooled limits give 66 quantitative checks. Exact replay gives 97 checks in total. Each row has equal weight. The change axis squares edge differences before averaging over ordered network pairs. A first-sweep stop records ten scan checks and 66 lower-bound comparisons. A passing bound only means failure has not yet been proven. The contract defines valid inputs, so malformed data tests target candidate outputs and mutations.

## Native Docker trials with Harbor 0.28.0

| Agent | Reward | Exceptions | Verification s | Inside s | Peak bytes | Pass | Fail |
|---|---:|---:|---:|---:|---:|---:|---:|""")
native={}
for mode in ('oracle','nop'):
    job=root/'synth/b-verify-jobs'/(task+'-'+mode)
    trial,=job.glob('*/result.json')
    record=read(trial)
    assert record['exception_info'] is None and record['reward_valid']
    timing=record['verifier']
    end,start=[dt.datetime.fromisoformat(timing[k].replace('Z','+00:00')) for k in ('finished_at','started_at')]
    sec=(end-start).total_seconds()
    logs=trial.parent/'verifier'
    reward=float((logs/'reward.txt').read_text())
    assert reward==record['verifier_result']['rewards']['reward']==int(mode=='oracle')
    r=read(logs/'results.json')
    native[mode]=r
    line(f"| {mode} | {reward} | 0 | {sec:.6f} | {r['seconds']:.6f} | {r['peak_bytes']} | {r['counts']['pass']} | {r['counts']['fail']} |")
    if mode=='oracle':
        duration=sec
        assert sec<=150 and r['counts']['pass']==97
        line_oracle=r
line(f"""
The 600 s timeout is {600/duration:.2f} times the native oracle verification duration. The inner limit is 570 s. Memory is sampled every 0.2 s against 1,879,048,192 bytes of anonymous plus shared memory with summed RSS fallback. Oracle memory headroom is {100*(1-line_oracle['peak_bytes']/1879048192):.2f}%. Native receipts are in synth/b-verify-jobs under the task ID with oracle and nop suffixes.

## Private controls

| Control | Reward | Pass | Fail | Total | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|""")
controls={}
for name in 'nop standalone-bypass static strong round2 round1 mutation nonfinite tamper'.split():
    logs=b/name/'log'
    assert float((logs/'reward.txt').read_text())==0
    r=controls[name]=read(logs/'results.json')
    c=r['counts']
    line(f"| {name} | 0.0 | {c['pass']} | {c['fail']} | {c['total']} | {r['seconds']:.6f} | {r['peak_bytes']} |")
line("""
The bypass supplies an independent projection and Pearson script that the locked wrapper ignores. Static fits ridge regressions with nuisance columns and uses a library mean. Round 2 is byte-identical to the archived winning blind2/strong implementation. It fits the nonlinear scanner with 160 bounded L-BFGS-B iterations, Student residuals and state priors. It matches covariance moments across both rotations and propagates carry through centered profiles. Strong adds a second bounded fit of up to 180 iterations with inverse estimated spatial covariance regularized by 4% identity, then re-estimates recruitment and refines FC. Round 1 is an additional archived control. Mutation writes to the signal, nonfinite returns NaNs and tamper substitutes the fixed expert file.

To reproduce, build the task environment with the designated bmebench-b-"""+task+""":verify tag and run bash b-controls/r3/run.sh strong round2 from this authoring directory. The first sweep uses indices 0, 3, …, 27. R03 and R08 correspond to indices 6 and 21. Divide each first-sweep error by √3 to reproduce its regime bound. Full-precision inputs to the comparisons are in the JSON receipts.

## Numeric audit

Headroom equals 100 × (1 − oracle / ceiling). Both control columns are rigorous lower bounds. Display rounding occurs after comparison.

| Family | Axis | Oracle | Ceiling | Headroom | Strong bound | Round 2 bound |
|---|---|---:|---:|---:|---:|---:|""")
def metrics(r):
    return {(c['family'],c['axis']):c for c in r['cases'] if 'axis' in c}
oracle=metrics(native['oracle'])
strong,old=map(metrics,[controls['strong'],controls['round2']])
assert len({k[0] for k,c in strong.items() if not c['passed']})>=2
for (family,axis),c in oracle.items():
    key=family,axis
    val,cap=c['value'],c['limit']
    margin=100*(1-val/cap)
    assert margin>=15
    line(f"| {family} | {axis} | {val:.10f} | {cap:.6f} | {margin:.4f}% | {strong[key]['value']:.10f} | {old[key]['value']:.10f} |")
for r in (native['oracle'],controls['strong'],controls['round2'],controls['static'],controls['round1']):
    rows=[c for c in r['cases'] if 'errors' in c]
    for (family,axis),c in metrics(r).items():
        j='Retained Censored Run Windows Change Cohort'.split().index(axis)
        entries=[x['errors'][j] for x in rows if family=='Pooled' or x['family']==family]
        assert abs(math.sqrt(sum(e*e for e in entries)/(30 if family=='Pooled' else 3))-c['value'])<1e-14
(a/'B-REPORT.md').write_text('\n'.join(out)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=duration,total_hidden_cases=97,wrong_controls_failed=9,independent_oracle_verified=True),indent=2)+'\n')
