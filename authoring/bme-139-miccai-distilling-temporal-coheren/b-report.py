from pathlib import Path
import json,datetime
a=Path(__file__).resolve().parent
b=a/'b-controls'
def load(p):return json.loads(p.read_text())
def job(agent):
    root=a.parents[1]/'synth/b-verify-jobs'/(a.name+'-'+agent)
    trial=next(root.glob('*/result.json'))
    v=load(trial)['verifier']
    dt=datetime.datetime.fromisoformat
    duration=(dt(v['finished_at'])-dt(v['started_at'])).total_seconds()
    p=trial.parent/'verifier'
    return load(p/'results.json'),duration,load(root/'result.json')['stats']['n_errored_trials'],(p/'reward.txt').read_text().strip()
o,t,e,r=job('oracle')
n,nt,ne,nr=job('nop')
def control(name):return load(b/name/'logs/results.json')
s=control('strong')
assert o['cases']==control('oracle')['cases'] and o['families']==control('oracle')['families']
assert n['counts']==control('nop')['counts']
print(f"""# Independent review — repair required

The oracle fails the weak-capsule regime. All 48 individual safety checks pass and all pooled metrics pass. The independent strong control fails supervision in torsion, flexure, gain and weak capsule, plus the pooled supervision ceiling.

## Reproduction

Run from the benchmark root. The native jobs are already recorded under `synth/b-verify-jobs/{a.name}-{{oracle,nop}}`. Use fresh job names for a repeat. The separately replayed offline oracle matched all 48 native records and 13 aggregate records exactly.

```bash
id={a.name}
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/replay.sh oracle strong static standalone-bypass nop invalid crash
docker rmi -f bmebench-b-$id:verify
```

In `tests/phantom.py`, call `case(i)` with the zero-based IDs below. The capsule peak falls from 0.33 to 0.16 while the exterior echo retains a peak of 0.14. The gland still has a narrow bright interface and motion remains smooth. The failing metric is mean absolute probability error inside the inclusive three-pixel material band, averaged equally across these four sweeps.

| Case | Seed | Oracle supervision | Strong supervision |
|---|---|---|---|""")
for i in range(32,36): print(f"| {i} | {831739+107*i} | {o['cases'][i]['metrics'][1]} | {s['cases'][i]['metrics'][1]} |")
print(f"""
The mean is {o['families']['weak_capsule']['metrics'][1]} against 0.031. For 15% headroom it must reach 0.02635 or lower. Improve the persistent bias estimate when capsule contrast falls, especially on case 33. Recheck other regimes after changing repair. The public signal description specifies no minimum capsule contrast. The frozen verifier uses the same thresholds everywhere.

## Native Harbor 0.28.0 on ARM64

| Agent | Reward | Exceptions | Verify seconds | Passed | Failed |
|---|---|---|---|---|---|
| oracle | {r} | {e} | {t} | {o['counts']['pass']} | {o['counts']['fail']} |
| nop | {nr} | {ne} | {nt} | {n['counts']['pass']} | {n['counts']['fail']} |

The 600 s timeout is {600/t:.2f} times oracle verification time. Sampled peak combined parent and worker RSS was {o['peak_bytes']} bytes against 3221225472. RSS sampling every 50 ms may double-count shared pages or miss brief peaks. The contract specifies CPU and zero GPUs. No VRAM was required.

The public task omits an explicit network policy. Harbor defaults to public access. Set `network_mode = "no-network"` in the environment section and refresh the public hash before release. All manual control and oracle replays used Docker with networking disabled.

## Controls

Counts include 48 per-case checks, 12 regime means, the pooled mean and one execution check. A source rejection fails all dependent checks. Unexecuted cases carry an error. The metric table below uses arithmetic means without display rounding for the input values.

| Submission | Pass | Fail | Reward | Failure |
|---|---|---|---|---|""")
for key,reason in [('nop','unchanged starter'),('standalone-bypass','phase correlation replacement of fixed pipeline'),('static','zero flow and mean logits'),('strong','quadratic registration and bidirectional repair'),('invalid','NaN output'),('crash','exception in repair')]:
 d=control(key)
 print(f"| {key} | {d['counts']['pass']} | {d['counts']['fail']} | {(b/key/'logs/reward.txt').read_text().strip()} | {reason} |")
print("""
The strong control initializes translations by phase correlation, fits a quadratic displacement field by robust multiscale Gauss–Newton, samples normal profiles for echo maxima, regresses the shared feature bias with robust weights and smooths corrected logits in both time directions using inverse flow. Full outputs are under `b-controls/*/logs/`.

## Design and audit

The 13 public hashes matched. No public provenance or host identifiers were found. The authorized ARM64 base inherits root. The existing tests were moved unopened to `b-original-tests`. The independent replacement was frozen in `b-freeze.sha256` before oracle execution. Upstream revision 70c2a742619b805201c9a4640ceae51fe48cbf4a contains the distillation, image confidence, local warped and global background prototype terms in `vid_main_flip_kd_proto_ddp.py` lines 39–48 and 228–316. The grader runs the supplied seven-step adaptation with these terms and the supplied tensor sampler and loss.

A fresh eight-file snapshot checks the fixed six hashes and both edits. An unprivileged worker receives calibration arrays over pipes through the fixed pipeline. The parent generates independent sweeps with common scanner coefficients and channel mixing, evaluates full-grid finite differences including the aperture corners, checks both output ranges and finiteness, adapts the head and deploys on eight unseen frames. No workspace predictions enter scoring. Isolation protects the scoring process but does not prevent arbitrary reads of world-readable files. The 12 regimes vary translations, rotation, pressure, bending, complex scatterer decorrelation, moving shadow, gain, capsule strength, secondary reflection, lobulation and drift.

## Measured errors

Headroom is the percentage of the ceiling left unused. Determinant margins below are measured relative to the allowed excursion from identity.

| Regime | Axis | Oracle | Strong | Ceiling | Headroom |
|---|---|---|---|---|---|""")
for key,v in o['families'].items():
 cap=[.0755,.0257,.0199,.0775,.183] if key=='pooled' else [.174,.031,.0222,.086,.204]
 for axis,x,y,c in zip(o['axes'],v['metrics'],s['families'][key]['metrics'],cap):
    print(f'| {key} | {axis} | {x} | {y} | {c} | {100*(1-x/c):.3f}% |')
for key,c in [('area',.10),('worst',.065),('det_min',.55),('det_max',1.55)]:
 fn=min if key=='det_min' else max
 x,y=[fn(row[key] for row in data['cases']) for data in (o,s)]
 offset=1 if key.startswith('det') else 0
 print(f'| extrema | {key} | {x} | {y} | {c} | {100*(1-(x-offset)/(c-offset)):.3f}% |')
