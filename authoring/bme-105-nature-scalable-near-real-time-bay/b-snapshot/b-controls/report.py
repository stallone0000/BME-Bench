from pathlib import Path
from datetime import datetime
import json
here=Path(__file__).resolve().parent
a=here.parent
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
def duration(x):
    return (datetime.fromisoformat(x['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(x['started_at'].replace('Z','+00:00'))).total_seconds()
data={}
lines=[]
emit=lines.append
emit("""# Independent grading report

**Decision — needs_a_repair.** A 64-start greedy selection and single-exchange solver scored 1.0 twice. It uses all five features and no oracle code. This finding applies to this independent workload distribution. It does not contradict results measured on the earlier calibration suite.

## Scope and independence

All 17 public manifest entries matched. Review found no identifying publication references, individual authors, private paths, hosts or mirrors. The institutional license is retained. The authorized compbio-gpu ARM64 image runs as root. The contract calls for CPU only. The real C++ tree, population model, event sweep and driver remain linked.

I moved the previous tests unopened to prior-b and wrote the generator, independent reference and verifier before reading the solution. The first run exposed a serialization defect. The generator emitted seven groups for headers declaring five or six. I fixed the slice and asserted header consistency. Initial and corrected hashes are in b-controls. Seeds, thresholds and scoring stayed fixed. All reported results use the corrected freeze. Prior Harbor directories were renamed with timestamp suffixes.

## Verification

Each of 12 independently launched ensembles contributes equally to the pooled result. All 12 and the pooled row are mandatory. The reference intersects ancestor paths before masking, sums upstream flip parity, splits intervals at knots and events, and integrates inverse size analytically. The merger density counts all branches. Attachment updates only visible branches from a unit stem mass. The grader uses independent normalized weights, period means, full-ensemble centers and all ordered early/late products. It averages normalized squared errors at F, 2F and 4F with equal weight.

Seeds start at 891073 plus case index, with separate deterministic topology streams. Regimes cover staggered sampling, staircase knot mergers, nested and tied marks, missing subtrees, a 256-flip edge, nearly flat logs at shifted dates, a population trough, recurrent flips, simultaneous events, pre-root probes, mixed curve families and the maximum draw, tip and probe counts. Every case includes repeated probes.

Protected files are hashed before fresh compilation. A pre-initialization syscall filter blocks common file, process and network operations. These checks do not establish security against arbitrary native code. Per-process limits are 2 GiB address space and 32 MiB output, with 100 seconds for compilation and 30 per case. Controls use 3 GiB containers. The verifier rejects crashes, timeouts and malformed output. Separate parser checks rejected nonfinite values, duplicate and out-of-range indices, short rows and trailing output. Invalid biological input has no contractual behavior and was excluded.

## Native Harbor 0.28.0

| Agent | Reward | Trial seconds | Verification seconds | Exceptions |
|---|---:|---:|---:|---:|""")
for name in ['oracle','nop']:
    root=jobs/(task+'-'+name)
    p=next(root.glob('*/verifier/results.json'))
    trial=read(p.parents[1]/'result.json')
    assert trial['exception_info'] is None and read(root/'result.json')['stats']['n_errored_trials']==0
    data[name]=read(p)
    seconds=duration(trial['verifier'])
    if name=='oracle': oracle_time=seconds
    emit(f"| {name} | {(p.parent/'reward.txt').read_text().strip()} | {duration(trial)} | {seconds} | 0 |")
emit(f"\nThe 600-second timeout permits {600/oracle_time:.2f} times the measured oracle verification duration. Peak child RSS including compilation was {data['oracle']['peak_child_kib']} KiB.\n")
names=['standalone-bypass','decoupled','balanced','strong-competent-baseline','repeat']
for name in names:data[name]=read(here/name/'logs/results.json')
emit("""## Control matrix

The bypass compiles separately and emits fabricated rows through a replaced driver. Integrity validation stops it before scoring. Decoupled solves the biology and takes the first indices. Balanced replays the archived four-axis winner unchanged. The updated solver extends that independent implementation to all five Gram matrices and the current group ceilings. It greedily builds a permutation from perturbed starts, minimizes the sum of squared scaled losses across the three nested prefixes by best single exchanges, then picks the best of 64 starts. Repeat uses a fresh build. Run check.sh from the repository root with bash and the control name, passing the strong source directory as the second argument for repeat.

| Run | Pass | Fail | Reward | Failed rows by axis L/M/D/C/X |
|---|---:|---:|---:|---|""")
axes=['lineage','marker','dispersion','change','covariance']
for name,d in data.items():
    cnt=d['counts']
    misses='/'.join(str(d['families'][k]['fail']) for k in axes)
    emit(f"| {name} | {cnt['pass']} | {cnt['fail']} | {float(not cnt['fail'])} | {misses} |")
oracle=data['oracle']['cases']
strong=data[names[-2]]['cases']
assert [c['penalties'] for c in strong]==[c['penalties'] for c in data['repeat']['cases']]
emit("""
Blocked or unavailable rows count as failed. The updated baseline reproduced all penalties exactly. L, M, D, C and X denote lineage, marker, dispersion, change and covariance.

## Numerical checks

| Quantity | Worst oracle error | Ceiling | Margin |
|---|---:|---:|---:|""")
for key,cap in [('density',2e-8),('joint',2e-9),('mass',1e-10),('range',1e-12)]:
    worst=max(c[key] for c in oracle[:-1])
    emit(f'| {key} | {worst} | {cap} | {100*(1-worst/cap):.4f}% |')
limits=[[.022,.0127,.1028,.0264,.2618],[.031,.0122,.1304,.0237,.3185],[.034,.012,.1401,.0306,.3227],[.0224,.0096,.1048,.021,.24]]
emit("""
## Continuous penalties

Margin equals 100 × (1 − oracle / ceiling). The last row of each axis across cases is represented by the pooled comparison.

| Regime | Axis | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|""")
margins=[]
for i,(o,s) in enumerate(zip(oracle,strong)):
    for axis,x,y,cap in zip(axes,o['penalties'],s['penalties'],limits[i%3 if i<12 else 3]):
        margins.append(100*(1-x/cap))
        emit(f"| {o['name']} | {axis} | {x} | {y} | {cap} | {margins[-1]:.2f}% |")
emit(f"""
Minimum oracle panel margin was {min(margins):.2f}%. Each ensemble draws equal numbers from F latent topology modes. That structure can make stratification unusually effective. Future calibration should include unequal mode frequencies and greater within-mode variation, then validate the ceilings on fresh ensembles against this passing control. Preserve the biological and numerical requirements.""")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
defect=f"Strong 64-start five-axis greedy exchange baseline passed 13/13 twice with reward 1.0. Pooled lineage, marker, dispersion, change, covariance respectively. Oracle {oracle[-1]['penalties']}, baseline {strong[-1]['penalties']}, ceilings {limits[-1]}. All individual comparisons are in B-REPORT.md."
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[defect]),indent=2)+'\n')
