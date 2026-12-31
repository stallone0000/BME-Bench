from verify_receipts import *

runs = oracles + controls + ['archived_replay']
data={run:check(run) for run in runs}
evidence=json.loads((results/'checks.json').read_text())
clock=max(data[r]['runtime']['worker_sec'] for r in oracles)
wall=max(data[r]['runtime']['total_verify_sec'] for r in oracles)
room=[h for r in ['dev','fresh'] for h in evidence[r]]
failed=sum(bool(v) for v in evidence[controls[1]].values())
status=json.loads((base/'r0-private/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1, wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=failed, r0_winner_reward=0.0,
    r0_archived_replay_reward=1.0,dev_seed=31729061, validation_seed=int(fresh),
    oracle_rewards={r:data[r]['reward'] for r in oracles},
    binding_headroom_pct=[round(min(room),3),round(max(room),3)],
    worker_headroom_x=round(480/clock,2),verifier_headroom_x=round(600/wall,2),
    evidence='r1-results/',real_system_mechanisms=[
    'Two telemetry clocks and latent distal gain and coupling',
    'Unmarked delayed exposures and per-camera association errors',
    'Physical pose recovery under optical loss and shared encoder jumps',
    'Part-resolved perspective, velocity and acceleration fields'])
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
out=[]
add=out.append
add(f"""# Role A verification, round 1

The recovered winning module passed 83/83 checks on the archived tests and reproduced the full original metrics dictionary exactly. On the frozen round-one suite the same file returned valid poses throughout, passed all six integrity checks and earned **0.0**. The oracle earned **1.0** in four Docker runs. All ten binding margins per seed were {min(room):.2f}% to {max(room):.2f}%.

## System and scope

The task remains one offline reconstruction function upstream of the surgical simulator's nine-channel action renderer. See PROVENANCE.md for the locally verified revision and source map. The public renderer, extension marker, signature, input sizes per scored clip and geometry are unchanged. The scoring implementation uses independent operators. The equivalence check covers 24 clips, three rendering paths and every plane. A worker receives observations through pipes. Ground truth and regime metadata remain in the grader. The public smoke test contains one stationary example.

Six mixed regimes of 108 clips yield 49,248 poses and 9,720 scored frames per suite. Each contains independent wrist and distal lags, an unknown full distal transmission matrix, camera queue bursts, independent per-view jaw permutations, optical occlusion, false detections, drift and shared encoder discontinuities. R01 stresses transport, R02 jaw closure, R03 queueing, R04 cross-coupling, R05 partial visibility, R06 their combination. In particular, a row-synchronous telemetry jump crosses the two buses at different physical times. A plausible stale image can pull the inferred depth toward a false stereo match. Over-smoothing suppresses fast corrections and under-smoothing increases motion error. The score tests part Dice, depth, local articulation, projected and axial velocity, and acceleration magnitude. It applies both a pooled cap and a separate cap to every regime on each axis, with physical bounds on every row.

The reference removes coincident telemetry steps, estimates wrist alignment from centred fiducial paths and pilots a flexible distal trajectory. It profiles the seven distal clocks against a banded optical and telemetry system, eliminating pose variables to recover a regularized inverse transmission matrix. Robust updates resolve independent tip permutations and reassign delayed exposures. The worker budget is 480 seconds and 3 GiB peak RSS. This is offline phantom simulation on CPU. There is no clinical performance claim or live round-one frontier solve.

## Calibration and replication

Development used seed 31729061 and cross-calibration used 66538140. The pilot exposed large depth errors under delayed views. Reassociating exposures and profiling the distal clock improved registration, while excessive fourth-difference smoothing hurt rapid-motion accuracy. The final workload uses 108 clips per regime for more stable means. Pilot and v2/v3 logs used provisional thresholds. The final task hashes were frozen before drawing holdout seed {fresh}. Only the generator seed changed for validation. Both repeats reproduced the full metrics dictionaries exactly. The table uses 100 × (1 − error / cap), taking the largest regime mean separately per axis. Easier nonbinding regimes have more room. Raw individual values and every check are in r1-results/.

| Scope | Error | Limit | Dev | Margin | Holdout | Margin |
|---|---|---:|---:|---:|---:|---:|""")
c=data['dev']['metrics']['ceilings']
for i,cap in enumerate(row(c['pooled'])+row(c['regime'])):
    fields=['Pooled' if i<5 else 'Worst',keys[i%5],str(cap)]
    for run in ['dev','fresh']:
        fields.extend([f'{binding(data[run])[i]:.8f}',f'{evidence[run][i]:.2f}%'])
    add('| '+' | '.join(fields)+' |')

add(f"""
## Docker receipts

The slowest worker used {clock:.3f} seconds ({480/clock:.2f}× headroom). The slowest complete oracle verification used {wall:.3f} seconds ({600/wall:.2f}×). Each container ran offline on ARM64 with two CPUs, four thread caps of two, 4 GiB container RAM and zero GPUs. The measurements below are grader times. Harbor 0.28.0 parsed the task. These were direct Docker runs.

| Run | Checks passed | Reward | Seconds | Worker peak GiB |
|---|---:|---:|---:|---:|""")
for run in runs:
    d=data[run]
    add(f"| {run} | {d['counts']['pass']}/{d['counts']['total']} | {d['reward']} | {d['runtime']['total_verify_sec']} | {d['runtime']['peak_rss_gib']} |")
add("""
## Discrimination

The recovered winner fits a single clip-wide lag and a common label path. Its source is the original trial's nine recorded edits. The transcript and module digests are in a-controls/r0_winner/receipt.json. The strong baseline uses shared step recovery, separate wrist and distal clock searches with ridge regression on changes, independent jaw association, a robust full-clip nine-coordinate banded fit and increased distal drift variance to absorb calibration error. The decoupled estimator uses polynomial smoothing, common flow alignment and a constant optical calibration. The standalone control installs the recovered winner under a different module and passes its own smoke test while leaving the entry point untouched. Nop uses the unchanged starter.

| Control | Part | Depth | Joint | Velocity | Acceleration | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|""")
for r in controls[:3]:
    add('| '+r+' | '+' | '.join(f'{v:.7f}' for v in row(data[r]['metrics']['pooled']))+' | '+str(sum(bool(v) for v in evidence[r].values()))+'/6 |')
add("""
| Regime | Winner violations | Strong baseline violations |
|---|---|---|""")
for reg in evidence['r0_winner']:
    add('| '+reg+' | '+' | '.join(', '.join(evidence[r][reg]) or 'none' for r in controls[:2])+' |')

add("""
## Reproduction

Run from this private authoring directory. The test root override replays the archived tests on the same recovered file. Each invocation writes its test and submission hashes, JSON, reward and log under r1-results/. The frozen receipts can also be checked directly with `python3 -B verify_receipts.py`.

```bash
set -eu
id=${PWD##*/}
image=bmebench-a-$id:r1
docker build -t "$image" "../../tasks/$id/environment"
trap 'docker rmi -f "$image" || true' EXIT
./audit.sh
./check_ops.sh >r1-results/ops.log
TEST_ROOT="$PWD/../../easy-pool/${id}__round-0/tests" ./run.sh r0_winner archived_replay
for run in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    ./run.sh "$run"
done
for suffix in '' _repeat
do
    ./run.sh oracle "dev$suffix"
    ./run.sh oracle "fresh$suffix" "$(cat r1-results/holdout-seed)"
done
python3 -B verify_receipts.py
```
""")
(base/'A-REPORT.md').write_text('\n'.join(out))
