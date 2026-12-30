from pathlib import Path
from datetime import datetime
import json,math
base=Path(__file__).resolve().parent
task=base.parent.name
jobs=base.parents[2]/'synth/b-verify-jobs'
def load(path):
    return json.loads(path.read_text())
runs={}
seconds={}
for name in ['oracle','nop']:
    path=next((jobs/(task+'-'+name)).glob('*/verifier'))
    trial=load(path.parent/'result.json')
    assert trial['exception_info'] is None and trial['reward_valid']
    times=trial['verifier']
    seconds[name]=(datetime.fromisoformat(times['finished_at'])-datetime.fromisoformat(times['started_at'])).total_seconds()
    runs[name]=path
for key in ['standalone-bypass','malformed','static','strong','archived','nop']:
    runs['manual nop' if key=='nop' else key]=base/key/'logs/verifier'
results={k:load(p/'results.json') for k,p in runs.items()}
def rows(k):
    return results[k]['cases'][:12]
def reward(k):
    return (runs[k]/'reward.txt').read_text().strip()
assert all(r['counts']['total']==17 for r in results.values())
print(f"""# Blind verification of paired-cell dosimetry

**Needs Role A repair.** The native oracle passed 16 of 17 checks and earned 0.0. Record 2 exceeded the individual peroxide ceiling. Record 6 passed with insufficient headroom for both pulse and turnover. All pooled checks passed. The published contract and frozen data were kept unchanged after evaluation.

## Public audit and independence

All 14 public hashes matched PUBLIC-HANDOFF.md. No paper identifiers, personal accounts, machine names, private paths or mirror URLs surfaced. The standard license links were retained. The authorized physics-robotics arm64 base inherits root. The public code couples finite-pulse radiolytic sources, LET-dependent yields, dynamic water chemistry, detector memory and pathway integration through the upstream rate kernel and chunk driver. The task is offline and CPU only. I found no scoring ambiguity requiring a tie-break.

I set aside the pre-existing suite under preexisting-tests, wrote an independent generator and verifier and froze the files in b-freeze.sha256 before examining the solution or previous reports. This is a new draw. Results for earlier records do not establish the same margins here.

## Workload and checks

Records 0–11 use NumPy seeds 119088–119099. Each pair has equal record weight in the pooled RMS. In order they cover high dissolved oxygen and LET endpoints, finite oxygen depletion, acidic and alkaline shifts, zero and near-zero target oxygen, then microsecond bursts. Pulse counts span 24–30. Every train totals 30 Gy and includes final recovery to 500 s. Detector memory updates through missing gates. Noise includes channel drift, calibration offsets, six interval disturbances and both individual and common dropouts. The malformed control tests invalid returns. There is no requirement to handle invalid input outside the contract.

The verifier imports private copies of the fixed operators and checks immutable file hashes and chunk syntax. Each new Python process runs bench.py in /workspace with a temporary input and a new output path. Instrumentation counts reconstruction, chunk construction and every advance call. The driver computes instantaneous rates with the supplied kernel. The grader checks finite shapes, positivity, dose conservation, bounds and every state, turnover and transformed rate against a separate integration of submitted doses. The twelve mandatory record checks include the individual and joint limits. Five pooled checks carry equal record weights. Any failure forces zero reward.

The reference uses LSODA with a product-rule Jacobian and polynomial extension for internal trial states. A separate Radau run on records 0, 2, 8 and 10 differed by at most 1.52e-6 detector noise units, 1.28e-10 µM state, 3.44e-11 µM increment and 5.97e-8 transformed speed. On record 2 alone the state difference was 8.79e-11 µM or less. See b-controls/radau.log and depletion-radau.log.

## Native Harbor 0.28.0 and offline controls

Both native jobs completed with zero exceptions. Oracle verification took {seconds['oracle']:.6f} s and nop took {seconds['nop']:.6f} s. The 600 s timeout permits {600/seconds['oracle']:.2f}× the oracle duration. The highest sampled oracle process tree RSS was {max(x['peak_bytes'] for x in rows('oracle'))/2**20:.3f} MiB of 3072 MiB. Sampling every 50 ms can miss transient allocations or detached workers. The same-container checks cannot isolate hostile root code. Manual controls used two CPUs, no network and a 3 GiB Docker memory limit.

| Run | Passed | Failed | Failed records | Failed pool checks | Reward |
|---|---:|---:|---|---|---:|""")
for k,r in results.items():
    c=r['counts']
    failed=', '.join(str(i) for i,x in enumerate(rows(k)) if not x['pass']) or 'none'
    pool=', '.join(x['name'] for x in r['cases'][12:] if not x['pass']) or 'none'
    print(f"| {k} | {c['pass']} | {c['fail']} | {failed} | {pool} | {reward(k)} |")
print("""
The private controls reuse independent Role B implementations. Nop keeps the stubs. Standalone compiles an alternate driver and fails integrity. Malformed returns a wrong length or NaNs. Static propagates nominal doses with full chemistry. Strong uses LSODA, graded implicit sensitivity propagation, nonlinear swept-carrier fitting, jitter regularization and six robust inverse updates with offset and drift. Archived matches the previous_oracle inverse and span files byte for byte.

## Measured errors and limits

Pooled values below are dimensionless ratios against the public scales, including the paired peroxide and acidity RMS. Worst values are in contract units. Headroom is 100 × (1 − oracle / ceiling). The final column gives the minimum ceiling for 15% headroom at this observed error, rounded for display. Recheck discrimination before changing any limit.

| Check | Oracle | Strong | Archived | Ceiling | Headroom | Ceiling at 15% |
|---|---:|---:|---:|---:|---:|---:|""")
def line(name,cap,fn):
    a,b,c=[fn(k) for k in ('oracle','strong','archived')]
    print(f'| {name} | {a:.15g} | {b:.15g} | {c:.15g} | {cap:g} | {100*(1-a/cap):.4f}% | {a/.85:.15g} |')
for i,x in enumerate(results['oracle']['cases'][12:],12):
    line('Pooled '+x['name'],1,lambda k:results[k]['cases'][i]['ratio'])
limits=dict(Pulse=.00660,Peroxide=.000305,Oxygen=.000170,Acidity=.000215,Turnover=.00830,Rate=.00269)
for key,cap in limits.items():
    line('Worst '+key,cap,lambda k:max(x['scores'][key] for x in rows(k)))
line('Worst joint',1.45,lambda k:max(x['joint'] for x in rows(k)))
for i,key in enumerate(['state','increment','asinh speed']):
    line('Consistency '+key,[2e-6,2e-6,2e-4][i],lambda k:max(x['consistency'][i] for x in rows(k)))
print("""
## Reproducible counterexamples

Record 2 uses seed 119090, 26 pulses, measured oxygen 42 µM, target 2.2 µM, pH 6.9 and LET 0.8. Record 6 uses seed 119094, 30 pulses, measured oxygen 125 µM, target 35 µM, pH 7.6 and LET 1.7. All channels are missing at zero-based gates 49–51 for record 2 and 41–43 for record 6. Improve the inverse estimates on these records or recalibrate the individual limits and verify that strong and archived still fail. The independent chemistry checks are well inside tolerance.

| Record and axis | Oracle | Strong | Archived | Ceiling | Headroom | Ceiling at 15% |
|---|---:|---:|---:|---:|---:|---:|""")
for i in [2,6]:
    for key,cap in limits.items():
        line(f'{i} {key}',cap,lambda k:rows(k)[i]['scores'][key])
print(f"""
From the repository root, verify the manifest with `(cd tasks/{task}/tests && sha256sum -c ../../../authoring/{task}/b-freeze.sha256)`. Native results are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. The following commands rerun both jobs and controls, replacing their logs.

```bash
id={task}
b=authoring/$id/b-controls
bash "$b/harbor.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" standalone-bypass malformed static strong archived nop
docker rmi -f bmebench-b-$id:verify || true
```
""")
print("""## Sensitivity check for Role A

Rescoring the stored values with hypothetical individual ceilings of 0.0072 Pulse, 0.000383 Peroxide and 0.00856 Turnover gives the following counts. This changes no pooled scale, consistency limit, joint limit or other individual ceiling. These calculations are diagnostic only. Neither the contract nor the verifier uses these numbers.

| Implementation | Passing checks out of 17 | Remaining failing records | Failing pooled checks |
|---|---:|---|---|""")
limits.update(Pulse=.0072,Peroxide=.000383,Turnover=.00856)
for key in ('oracle','strong','archived'):
    bad=[str(i) for i,row in enumerate(rows(key)) if row['joint']>1.45 or any(row['scores'][k]>v for k,v in limits.items()) or 'consistency' in row['failures']]
    pool=[x['name'] for x in results[key]['cases'][12:] if not x['pass']]
    print(f"| {key} | {17-len(bad)-len(pool)} | {', '.join(bad) or 'none'} | {', '.join(pool) or 'none'} |")
