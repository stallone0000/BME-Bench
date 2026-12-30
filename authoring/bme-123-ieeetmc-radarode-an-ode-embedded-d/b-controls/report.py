from pathlib import Path
import json,datetime
base=Path(__file__).resolve().parent
task=base.parent.name
jobs=base.parents[2]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
runs={}
print("""# Independent verification, Round 1

**Needs Role A repair.** The oracle completed all 160 sessions and missed every one of the 30 limits. No acceptance threshold was changed. The public orientation increment bound permits a trajectory that the reference estimator cannot reliably decode.

## Preflight and design

All 12 public hashes matched. Inspection of names and contents found no identifying source, host, user, mirror or internal path. The authorized neuro-signal ARM64 base defaults to root. The CPU-only task uses both streaming heads and real PQRST dynamics. Replaying the upstream numerical bodies with equivalence.py gave bitwise equality for 81 × 200 samples, maximum absolute difference 0. No blocking inconsistency was apparent in the written scoring rules. The distributional problem appeared in the independent experiment.

The previous tests and controls were moved aside unopened. The replacement suite was hashed before solution access. See b-controls/frozen.sha256. The root parent stages only verified regular modules, compares fixed bytes, calls the two heads in fresh unprivileged forked children and transmits one epoch at a time. It accepts only a complete float64 matrix before advancing. The trusted parent assembles the concatenated session from its own copy of the supplied readout. No predictions from disk enter scoring. Each child has a distinct UID. This isolates ordinary session state and future inputs but does not certify arbitrary hostile native code against every prohibited runtime action.

One integrity check, 160 session checks and 30 aggregate checks give 191 binary cases. Four equally weighted groups each contribute 40 sessions. Each of six metric families has four regime gates plus a pooled gate. Every gate is mandatory. Invalid sessions suppress affected aggregates. The 580 s watchdog starts with a failure receipt. Linux wait4 supplies peak RSS, with rejection at 3 GiB. Separate negative probes rejected NaN, float32, incorrect shape, bounds, coincident anchors and an exception (b-controls/probes.log).

The generator combines recovery transients, alternating contractions, fast reflected pairs and abrupt posture changes with crossed stresses including endpoint gains and signed delays, sparse pilot contamination, heteroscedastic receivers, burst overlap, varying four-source motion, extreme beat intervals and irregular bounded orientation. The private audit checked all 7,680 beats including propagated state, reference norms, coordinate bounds and true timing. Maximum orientation step was 0.28496300467869423.

## Native Harbor 0.28.0

| Agent | Reward | Verify s | 600 s / verify | Exceptions | Peak child KiB |
|---|---:|---:|---:|---:|---:|""")
for mode in ['oracle','nop']:
    job=jobs/(task+'-'+mode)
    trial=next(job.glob('*/result.json'))
    d=read(trial)
    v=d['verifier']
    t=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    errors=read(job/'result.json')['stats']['n_errored_trials']
    folder=trial.parent/'verifier'
    runs[mode]=read(folder/'results.json')
    peak=max(c.get('peak_KiB') or 0 for c in runs[mode]['cases']) or 'unavailable'
    print(f"| {mode} | {(folder/'reward.txt').read_text().strip()} | {t:.6f} | {600/t:.3f} | {errors} | {peak} |")
print("""
Both jobs completed without verifier exceptions and within the required time margin. Native receipts are under synth/b-verify-jobs in the task's -oracle and -nop job directories. The host cost-map fallback warning did not affect offline scoring.

## Discrimination

| Run | Passed | Failed | Session passes | Accuracy passes | Reward |
|---|---:|---:|---:|---:|---:|""")
for mode in ['standalone-bypass','static','strong','r0','smooth']:
    runs[mode]=read(base/mode/'results.json')
for mode,d in runs.items():
    a=d['cases']
    assert len(a)==191
    print(f"| {mode} | {d['counts']['pass']} | {d['counts']['fail']} | {sum(c['pass'] for c in a[1:161])}/160 | {sum(c['pass'] for c in a[161:])}/30 | {float(all(c['pass'] for c in a))} |")
print("""
The five negative controls were the native starter, a compiled standalone predictor writing an ignored artifact, evenly spaced anchors with zero controls, an independent classical estimator, and the byte-verified Round 0 winner. The strong implementation uses bankwise robust pilot regression, covariance whitening, dynamic programming, fractional template least squares, repeated echo cancellation, shared orientation fitting and recursive inversion of both states. It delivered every session. Smooth is a diagnostic oracle replay only.

## Exact means and limits

Headroom is 100 × (limit − oracle) / limit. The required minimum is +15%. R, RR and T use ms, Wave and Cycle use mV, Peak is fractional.

| Group | Axis | Oracle | Strong | Limit | Headroom % | Smooth oracle |
|---|---|---:|---:|---:|---:|---:|""")
for o,b,s in zip(*(runs[k]['cases'][161:] for k in ['oracle','strong','smooth'])):
    print(f"| {o['name']} | {o['family']} | {o['value']} | {b['value']} | {o['limit']} | {100*(1-o['value']/o['limit']):.3f} | {s['value']} |")
print("""
## Reproducible counterexample and repair

For global session k = 0…159 the seed is [805173, k]. In tests/signals.py each epoch starts at a random orientation in [−0.65, 0.65] or alternating ±0.89 for Reposition. Each later beat adds an independent uniform increment in [−0.285, 0.285] and clips to [−1, 1]. This obeys the only stated within-epoch regularity constraint. The oracle's fit_tilt uses a strong third-difference penalty and a periodic model. Role A's r1/validation-oracle/phantom.py uses sinusoidal orientation with small jitter.

The private paired.sh replay retains every RNG draw and sets p = 0.72 sin(0.29 m + phase) immediately after the original update. Only the orientation applied to the primary and secondary packets changes. This brings every accuracy gate into range on the identical electrical targets, calibration, reflections, motion and noise. The paired result demonstrates sensitivity to the trajectory law. It does not establish that every possible estimator must fail.

Role A should either support irregular bounded increments in the estimator and recalibrate the 30 limits on independent mixed trajectories, or explicitly specify the smooth orientation model, frequency, amplitude and jitter bounds in the public contract and validate on that domain. Recheck the 15% margin on every axis and rerun the strong control and prior winner. Raising the limits alone risks accepting the strong estimator on some axes.

From the repository root, activate the Harbor environment and use unused job names for new evidence. The paired mount is private and leaves tests unchanged.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b="$PWD/authoring/$id/b-controls"
(cd "tasks/$id/tests" && sha256sum -c "$b/frozen.sha256")
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-recheck-$agent"
done
docker build --network none -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$b/run.sh" static standalone-bypass strong r0
bash "$b/paired.sh"
docker rmi -f "bmebench-b-$id:verify"
```
""")
