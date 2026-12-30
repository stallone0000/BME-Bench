from pathlib import Path
import json,datetime,shutil
b=Path(__file__).resolve().parent
a=b.parent.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
times={}
for agent in ('oracle','nop'):
 job=jobs/(a.name+'-'+agent)
 trial=next(job.glob('*/result.json'))
 d=json.loads(trial.read_text())
 v=d['verifier']
 times[agent]=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
 shutil.copy(trial,b/(agent+'-trial.txt'))
 for file in ('results.json','reward.txt','test-stdout.txt'):
  shutil.copy(trial.parent/'verifier'/file,b/(agent+'.'+file if file!='results.json' else agent+'.json'))
 print(agent,times[agent],d['exception_info'],(b/(agent+'.reward.txt')).read_text())
data={p.stem:json.loads(p.read_text()) for p in b.glob('*.json')}
o=data['oracle']
s=data['strong']
out=[]
def put(x): out.append(x)
put("""# Round 3 independent verification

## Scope and checks

All ten public file hashes matched the handoff. I found no publication or infrastructure identifiers. Docker inherited root from the authorized ARM64 imaging base. The public CPU contract and zero GPU reservation take precedence over the stack label. Depth lifting, bidirectional confidence, weighted Procrustes, Euler correction and gated displacement use the fixed PyTorch operators. The benchmark exercises synthetic registration and makes no claim about patient safety.

I moved the previous tests aside unread and wrote the verifier before inspecting the solution. The initial freeze is in `b-controls/round3/original`. The original phantom was too small for the strain budget. Replaying exact commands without the unrepresentable wave gave 0.410993062% pooled strain against 0.325%. The first Harbor oracle passed 277/308, missing all 31 strain limits. After that run I multiplied CT size and camera translation by 1.6 together. This gives 0.257032881% with exact commands. Seeds, score code, ceilings and the displacement law stayed fixed. The final hashes are in `b-controls/round3/frozen.sha256`. All reported results below use this second freeze unless explicitly marked.

Seeds are 718419 + 103 times patient index. Each consecutive pair of patients stresses one of oblique pose, alternating extreme scale, dropout, spikes, tool coverage, rapid motion, calibration drift, descriptor decoys, load reversal and combined disturbances. Every patient has three exposed and three covered epochs. The generator checks clean reference geometry, both exposure ranks, scale observability and the rigid placement floor. A separate vectorized renderer cross-check is in `crosscheck.log`.

A disposable unprivileged worker receives one acquisition at a time. The parent checks fixed files and independently replays only numeric packets. The worker checks both stage calls and input snapshots. This guards against stale answers and accidental mutation. Python instrumentation inside the worker is not a security boundary against deliberately hostile code. The monitor samples anonymous, shared and kernel bytes every 40 ms and after replay. The 308 mandatory checks include 120 frame barriers, 186 accuracy comparisons, execution and memory. Early aborts count only checks reached. The binary reward requires all checks to pass.

## Native Harbor 0.28.0 and controls

| Run | Passed | Failed | Reward | Worker seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|""")
for name in ('oracle','nop','bypass','static','harmonic','strong','nan','support','mutate','strong-A'):
 j=data[name]
 k=j['counts']
 put(f"| {name} | {k['pass']} | {k['fail']} | {float(k['fail']==0):.1f} | {(format(j['worker_seconds'],'.4f') if 'worker_seconds' in j else '—')} | {j['peak_bytes']} |")
put(f"""
Harbor recorded zero exceptions. Oracle verification took {times['oracle']:.6f} s and nop took {times['nop']:.6f} s. The 600 s timeout is {600/times['oracle']:.2f} times oracle verification. Worker time and sampled memory margins were {100*(1-o['worker_seconds']/480):.2f}% and {100*(1-o['peak_bytes']/3/1024**3):.2f}%. The rigid floor means at pooled, worst regime and worst patient levels were {o['rigid_floor']} mm.

The bypass replaces the fixed engine with a standalone SVD implementation. Static uses iteratively reweighted rigid fitting and zero deformation. The harmonic control is the unchanged Round 2 winning implementation. The three malformed controls inject a NaN, restrict support to eleven vertices or change an input vertex. Strong-A uses the previous Role A verifier, whose 31 grouped cases have different granularity.

## Errors and headroom

For each scope the value shown is the largest mean for that metric. Headroom is the unused fraction of the ceiling. Machine precision values are in the JSON receipts.

| Scope | Metric | Oracle | Strong | Round 2 | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|""")
for n,scope in [(120,'Pooled'),(12,'Regime'),(6,'Patient')]:
 for key in ['initial','material','bed','lift','strain','increment']:
  def worst(j):
   return max((c for c in j['cases'] if c['name'].startswith(str(n)+' frames ') and c['name'].endswith(' '+key)),key=lambda c:c['value'])
  x,y,z=[worst(j)['value'] for j in (o,s,data['harmonic'])]
  m=worst(o)['maximum']
  put(f'| {scope} | {key} | {x:.10f} | {y:.10f} | {z:.10f} | {m} | {100*(1-x/m):.3f}% |')
put("""
## Reproducible counterexample

Start from the archived harmonic solver. Keep its descriptor bootstrap, dual exposure robust normal equations, camera and bias fit, load inversion, nonlinear bed prediction and history. In exposed views independently fit six unconstrained sine and cosine amplitudes. At the last exposed view take atan2 of each cosine and sine amplitude pair. Advance these three angles by the public formula using the current estimates. During coverage add the resulting fixed 0.055 mm wave to the observation fit and solve only for the active coefficients. No multi-view circular averaging or constrained phase optimization is needed by this baseline.

From the benchmark root run the commands below. The private controls contain the complete submission scripts. The second replay uses the archived Role A tests to separate fixture selection from solver behavior.

```bash
id=bme-104-ieeetmi-landmark-free-preoperative
docker build -t bmebench-b-$id:verify tasks/$id/environment
cd authoring/$id/b-controls/round3
bash run.sh strong harmonic static bypass nan support mutate
bash author-replay.sh strong
docker rmi -f bmebench-b-$id:verify
```
""")
(b/'draft.md').write_text('\n'.join(out))
put("""## Archived author suite

The author suite uses seed 385021. The oracle column comes from Role A's recorded `r3/dev.json`. The strong column comes from this round's independent execution against the archived tests.

| Pooled metric | Recorded oracle | Strong | Ceiling |
|---|---:|---:|---:|""")
ar=json.loads((a/'r3/dev.json').read_text())['cases'][-1]
sr=data['strong-A']['cases'][-1]
for k,x,y,m in zip(data['strong-A']['metrics'],ar['values'],sr['values'],sr['limits']):
 put(f'| {k} | {x:.10f} | {y:.10f} | {m} |')
put("""
## Repair recommendation

The largest strong-to-oracle ratio over all 186 matched accuracy comparisons was 1.034685, on patient 19 material error. A ceiling that leaves 15% unused by the oracle must be at least 1/0.85 times its error, or 1.176471 times as large. Tightening the existing ceilings alone cannot separate these implementations while preserving headroom.

The final exposed acquisition carries enough information for a single phase estimate to survive all three covered acquisitions. To test whether aggregation is necessary, make the final exposed view less informative about phase through partial bed occlusion while retaining the published rank, sampling and noise guarantees. Check the conditioning of phase after projecting out the active displacement modes and verify that earlier probes jointly recover it. Evaluate both solvers on held-out anatomies and keep the exact-command strain check when changing mesh dimensions. Re-run the archived control and this forecast control before the next handoff.
""")
heading="""# Round 3 independent verification

**Decision: needs_a_repair.** The single-probe forecast passed 308/308 on the independent suite and 31/31 on the author's suite. The unchanged previous winner failed 124 checks. The new baseline violates the mandatory discrimination criterion.
""".replace('Decision: needs_a_repair.', 'Role A repair required.')
(a/'B-REPORT.md').write_text('\n'.join(out).replace('# Round 3 independent verification',heading))
