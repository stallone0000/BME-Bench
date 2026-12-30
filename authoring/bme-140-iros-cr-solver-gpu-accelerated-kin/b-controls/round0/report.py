from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent
root=a.parents[1]
def load(f):return json.loads(f.read_text())
def job(k):return next((root/'synth/b-verify-jobs'/(a.name+'-'+k)).glob('*/result.json'))
def trial(k):return load(job(k).parent/'verifier/results.json')
o=trial('oracle')['cases']
s=load(b/'strong-competent-baseline/results.json')['cases']
w=load(b/'witness.json')
print("""# Independent verification, round 0

**Return for repair.** The reference planner fails six feasible scans and the pooled test. The independent standard solver passes every test. Changing just the ceilings cannot fix that ordering.

## Public review and freeze

All ten hashes matched PUBLIC-HANDOFF.md. No identifying paper, author, venue, source link, local path, host, username or mirror was found in the task material. The Apache license contains its organizational copyright notice and license URLs. The approved physics-robotics arm64 image inherits root. This is CPU-only per task.toml and the contract. The two class interfaces, chained constant-curvature geometry and routed tendon model form a real package task. I found no scoring ambiguity. The public input domain specifies no two-band obstacle layout or small-excursion prior.

I set aside the pre-existing tests unread in b-controls/original. I froze the new five files in b-controls/frozen.sha256 before opening the solution. No thresholds or workloads were changed after freeze.

## Workload and grading

Each family has two mandatory scans, one forward and one reversed with different phases. The pooled test is mandatory. The binary reward gives no partial credit. Each scan contributes 1/12 of each pooled power mean. Seeds are 93021 + 137 i. The 33-knot commands combine three rotating cumulative-bend modes and linear drift. Targets add nonstationary translation and rotation perturbations. Six to ten moving spheres track local shaft normals. Alternating azimuth forces closest approach between knots. The final family applies this motion to every exclusion. The other families cover straight endpoint limits, proximal reversal, distal bending, lag near both bounds and cross-axis gain variation.

The grader checks fixed source hashes, stages only Python modules, invokes both package classes as an unprivileged worker and reads fixed-size numeric results. It independently computes the calibrated mixture, stable exponential transforms, cumulative cable projections, simultaneous swept closest approaches for disks and spheres and all eligible self-pairs, individual limits and pooled power means. It checks the ramp and plan, shape, finite values, dtype and endpoints. It permits equivalent internal algorithms as the contract requires. No GPU is requested. The single worker has 2500 MiB address space, 510 s and capped binary output. Manual solver replays used 3 GiB containers. A NaN-return probe failed closed with 0/13. No malformed case dictionaries were passed to the planner.

## Native Harbor 0.28.0

| Agent | Trial | Pass | Fail | Reward | Verify seconds | Timeout ratio | Exceptions |
|---|---|---:|---:|---:|---:|---:|---:|""")
for k in ['oracle','nop']:
 j=load(job(k))
 dt=lambda key: datetime.datetime.fromisoformat(j['verifier'][key].replace('Z','+00:00'))
 secs=(dt('finished_at')-dt('started_at')).total_seconds()
 c=trial(k)['counts']
 print(f"| {k} | {job(k).parent.name} | {c['pass']} | {c['fail']} | {j['verifier_result']['rewards']['reward']} | {secs:.6f} | {600/secs:.2f}× | {int(j['exception_info'] is not None)} |")
print("""
## Discrimination

| Control | Pass | Fail | Reward | Method |
|---|---:|---:|---:|---|""")
for k,desc in zip(['nop','standalone-bypass','static','strong-competent-baseline'],['Starter','Compiled and ran standalone response and saved answer outside arm','Correct response with open-loop endpoint ramp','Full-batch damped Gauss–Newton with line search']):
 c=load(b/k/'results.json')['counts']
 print(f"| {k} | {c['pass']} | {c['fail']} | {(b/k/'reward.txt').read_text().strip()} | {desc} |")
print("""
The strong solver starts from the public ramp. It uses finite-difference pose derivatives, exact current and predecessor response Jacobians, analytic motor differences, three-scenario pose residuals, bend and motor penalties and swept exclusion penalties with increasing weights. It has no fixture access or special initialization. Self-clearance is independently checked in replay. Only three of four controls were rejected. There is no prior winner in round 0.

## Numeric comparison

Worst scan value or pooled value as labeled. Headroom is 100 × (limit − value) / limit for ceilings, reversed for floors. Negative values fail. Full precision is in the trial and control JSON files.

| Metric | Limit | Oracle | Strong | Feasible witness | Oracle headroom |
|---|---:|---:|---:|---:|---:|""")
for group,limits in [('peak',dict(command=1.86,realized=1.86,speed=3.90,accel=13.7,position=2.26,rotation=1.59,obstacle=.54,selfgap=.54)),('scan',dict(P=1.28,R=.88,V=1.39,A=4.68,J=24.4)),('pooled',dict(P=.90,R=.725,V=1.13,A=3.32,J=15))]:
 for k,v in limits.items():
  floor=k in ['obstacle','selfgap']
  def stat(rows):return rows[-1][k] if group=='pooled' else (min if floor else max)(r[k] for r in rows[:-1])
  x,y,z=[stat(q) for q in [[r['metrics'] for r in t] for t in [o,s]]+[w]]
  print(f"| {group} {k} | {'≥' if floor else '≤'} {v} | {x:.12g} | {y:.12g} | {z:.12g} | {(x/v-1)*(1 if floor else -1)*100:.3f}% |")
print("""
## Counterexamples

| Index | Regime | Oracle failures | Strong failures |
|---:|---|---|---|""")
for r,q in zip(o,s):print('|',r['index'],'|',r['family'],'|',', '.join(r['errors']) or 'none','|',', '.join(q['errors']) or 'none','|')
print("""
Scan 8 uses seed 94117. Its gain shear and ten moving spheres violate no input bounds. The reference planner reaches −4.940924 mm separation where +0.54 mm is required. The independent solver remains above +0.68 mm. For a separate sweep check, scan 10's witness has a 2.986894 mm knot minimum and only approximately 0.79 mm swept clearance.

The oracle's passages() always partitions the exclusions into two groups at the largest projected gap and estimates two passage centers by circle fitting. The public contract allows exclusions spread over multiple disks. This initialization is a plausible failure mechanism. Compare a pose-first ramp start with a guided start and retain the better independently replayed trajectory. If two moving passage bands are essential to the intended problem, specify their geometric bounds publicly. Rework the competing constraints and test this strong solver again before release. Require at least two independent baseline failures and 15% oracle headroom on all continuous axes.

## Reproduction from repository root

Both the oracle and strong solver reproduced byte-identical results.json files in separate Docker replays. The witness script checks each generated command against the public geometry and cable APIs and the independent scorer. It is never staged in the candidate package. Native logs are under synth/b-verify-jobs in the task ID directories suffixed -oracle and -nop.

```bash
id=bme-140-iros-cr-solver-gpu-accelerated-kin
t=$PWD/tasks/$id
b=$PWD/authoring/$id/b-controls
img=bmebench-b-$id:verify
sha256sum -c "$b/frozen.sha256"
docker build -t "$img" "$t/environment"
bash "$b/run.sh" nop standalone-bypass static strong-competent-baseline
docker run --rm --network=none -v "$t/tests:/tests:ro" -v "$b/witness.py:/witness.py:ro" -e PYTHONPATH=/tests:/workspace "$img" python3 /witness.py
docker run --rm --network=none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b/oracle-replay:/logs/verifier" "$img" bash -c 'bash /solution/solve.sh && bash /tests/test.sh'
docker rmi -f "$img" || true
```
""")
