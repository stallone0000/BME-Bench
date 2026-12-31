"""Render the private handoff from verified receipts."""
from verify_receipts import *
data={run:check(run) for run in oracles+controls+['archived_replay']}
for name in ['dev','fresh']:
    assert data[name]['metrics']==data[name+'_repeat']['metrics']
heads=[v for name in ['dev','fresh'] for r in margins(data[name]).values() for v in r.values()]
binding_heads=[v for name in ('dev','fresh') for v in binding(data[name])]
runtime=max(data[name]['runtime']['elapsed_sec'] for name in oracles)
status=json.loads((base/'r1-private/A-STATUS.json').read_text())
for k in ['r0_winner_reward','r0_archived_replay_reward']:status.pop(k,None)
status.update(round=2,status='ready_for_b',real_system_mechanisms=[
    'Articulated needle-driver state estimation before the original action-field renderer',
    'Rotation-dependent tool-centre registration and cable coupling across two clocks',
    'Heteroscedastic packet translations, queue delays and missing, swapped and displaced detections',
    'Five pooled and twenty regime-specific raster and motion error ceilings'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
    r1_winner_reward=data['r1_winner']['reward'],r1_archived_replay_reward=data['archived_replay']['reward'],
    dev_seed=173853389,validation_seed=int(fresh),
    oracle_rewards={run:data[run]['reward'] for run in oracles},
    binding_headroom_pct=[round(min(binding_heads),4),round(max(binding_heads),4)],
    all_ceiling_headroom_pct=[round(min(heads),4),round(max(heads),4)],
    worker_headroom_x=round(480/runtime,3),verifier_headroom_x=round(600/runtime,3),evidence='r2-results/')
out=[]
add=out.append
add(f"""# Round 2 verification

The archived winner reproduced all 58 checks and every original metric on the archived task. The identical module scored **0.0** here. The reference scored **1.0** in both runs on each seed. Across all 25 continuous error limits on each suite, headroom ranged from {min(heads):.3f}% to {max(heads):.3f}%. The slowest reference run took {runtime:.3f} s, giving {480/runtime:.2f}× headroom against the measured 480 s budget.

Each of the five metrics has two binding limits. The pooled ratio is the pooled mean divided by its ceiling. The local ratio is the maximum over regimes of each mean divided by its own ceiling. These 10 margins per seed are {min(binding_heads):.3f}% to {max(binding_heads):.3f}%. Two individual nonbinding transport margins on validation (depth 24.15%, joint 25.87%) exceed 24%. Both are below 28%. The independent validation results are retained without retuning those caps.

## System boundary

The single offline entry point still reconstructs nine physically bounded coordinates at 30 Hz. Each suite scores 576 clips, 43,776 states and 8,640 raster frames. Seven additional calls exercise boundaries and sensor response. Four clips repeat in reverse regime order. The worker runs without ground truth or regime metadata. It must stay within 3 GiB peak RSS and two CPU threads. No network or GPU is needed.

The adapted upstream projection, differential and raster functions remain byte-identical through the extension marker. PROVENANCE.md maps the release and local revision. The Docker equivalence test compared both projections, all seven outputs of the renderer on three paths, and zero self-error across 24 clips. This is synthetic surgical simulation. No patient data or claim of clinical performance is involved.

## What changes the inference

The prior winner uses aligned telemetry, sparse smoothing, waveform fitting and correction of distal gain. A rotating registration error now creates apparent translation even with accurate wrist angles. Wrist motion also bends the cable bundle on the other clock. The two effects compete with real transport and jaw motion. Independent camera packet shifts can mimic disparity, timing error or tool displacement. Their variance switches without a flag. An unreliable absolute location can coexist with precise relative marker geometry. These effects overlap the original jumps, queue delays, swaps, occlusions and track corruption.

The reference aligns time and mounting geometry using wrist fiducials, allowing one delayed view. It profiles common packet translations with a variable precision and reassigns stale exposures. A banded trajectory solve estimates a rotating lever, distal calibration and wrist bend terms alongside pose increments, profiling the distal lag. The interface, five original error definitions, narrow public smoke and immutable geometry stay intact. The pooled ceilings are strictly below the average of the local ceilings on every axis. Satisfying each regime just at its limit would fail the pooled checks.

Registration depends on absolute image location, while articulation benefits from relative marker locations. A common image translation affects disparity and hence depth even if tip separation is exact. Increasing the weight on telemetry can suppress spurious motion in missing views while locking the estimate to a displaced mounting point. Stronger temporal smoothing attenuates the measured peaks in acceleration and sharp closure. The strong control meets the pooled acceleration limit while missing the other four. Removing only wrist bend loses joint accuracy in every regime while keeping the other pooled axes except depth inside their limits.

## Calibration and independence

The first pilot exposed an accumulation error in the shared lever estimate. The corrected pilot and full calibration used provisional limits. Development used 173853389 and 341871. The first freeze passed both suites but one local depth margin was 13.69% and one part margin was 28.37%. That initial holdout (152558747698720) became calibration data. The initial receipts and files remain under first-freeze. Three wrist lag misses in the development queue profile motivated allowing one stale head during wrist alignment. The updated alignment fixed those three misses. clocks.log documents residual errors on calibration clips. The reference does not have access to true alignments.
""")
add((results/'calibration-note.md').read_text().strip())
add(f"""
Final freeze hashes are in freeze.sha256. A new random seed {fresh} was drawn after freezing. The validation copy changes only MASTER_SEED. All task tests run within the same image as the submission with the specified thread caps. The repeat runs reproduce the entire metrics dictionaries exactly. All measured margins below use 100 × (1 − error / ceiling), without rounding before comparisons.

| Scope | Metric | Ceiling | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for n,row in limits.items():
    for k,c in row.items():
        vals=' | '.join(f"{data[r]['metrics'][n][k]:.8f} | {margins(data[r])[n][k]:.2f}%" for r in ('dev','fresh'))
        add(f'| {n} | {k} | {c} | {vals} |')
add("""
## Docker evidence

| Run | Reward | Checks | Seconds | Peak worker MiB | Regimes missing a ceiling |
|---|---:|---:|---:|---:|---:|""")
for r in ['archived_replay']+oracles+controls:
    d=data[r]
    rt=d['runtime']
    fail=sum(bool(v) for n,v in violations(d).items() if n!='pooled') if r in controls and r!='nop' else '—'
    add(f"| {r} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {rt['elapsed_sec']:.3f} | {rt['peak_rss_kib']/1024:.1f} | {fail} |")
add("""
The winner was restored from nine inspected edits. The complete replay metrics match the trial dictionary. Both the winner and the strong baseline pass import, boundary, sensor, validity, determinism and budget checks. The strong baseline fits both clocks, the lever and both coupling matrices, identifies delayed packets and uses marginal noise inflation with robust individual marker residuals. The fixed_mount and distal_only controls remove only lever estimation in the trajectory solve or wrist-to-distal coupling respectively. The static control fits a common clock and constant optical calibration over smoothed telemetry. The standalone bypass uses smoothed synchronous telemetry. The nop is the unmodified starter.

| Control | Part | Depth mm | Joint rad | Velocity | Acceleration |
|---|---:|---:|---:|---:|---:|""")
for r in controls:
    if r!='nop':
        add('| '+r+' | '+' | '.join(f"{data[r]['metrics']['pooled'][k]:.7f}" for k in keys)+' |')
add("""
The detailed failures by regime are in checks.json. All paths below are relative to the private authoring directory. The Docker runner uses a disposable copy of tests and submissions, cleanup traps, CPU and memory caps, and no network. Run verify_receipts.py against the retained files for a non-Docker recheck. The prior B and C reports refer to round 1. Independent round 2 review is pending.

## Reproduction

```bash
set -eu
id=${PWD##*/}
image=bmebench-a-$id:r2
docker build -t "$image" "../../tasks/$id/environment"
trap 'docker rmi -f "$image" || true' EXIT
./audit.sh
./check_ops.sh >r2-results/ops.log
TEST_ROOT="../../easy-pool/${id}__round-1/tests" ./run.sh r1_winner archived_replay
for ctrl in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop fixed_mount distal_only
do
    ./run.sh "$ctrl"
done
for suffix in '' _repeat
do
    ./run.sh oracle "dev$suffix"
    ./run.sh oracle "fresh$suffix" "$(cat r2-results/holdout-seed)"
done
python3 -B verify_receipts.py
```""")
(base/'A-REPORT.md').write_text('\n'.join(out)+'\n')
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
