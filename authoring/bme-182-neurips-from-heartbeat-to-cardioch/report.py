"""Construct the Round 2 handoff from checked Docker artifacts."""
from check import *
jobs = verify()
dev, fresh = jobs['dev1'],jobs['fresh1']
reps=[jobs[x] for x in ('dev1','dev2','fresh1','fresh2')]
heads=[h for r in (dev,fresh) for h in binding(r)]
individual=[h for r in (dev,fresh) for h in chain.from_iterable(margins(r))]
times = [r['resources']['elapsed_sec'] for r in reps]
ram = [r['resources']['total_vmhwm_mib'] for r in reps]
fresh_seed=int((a/'fresh_seed').read_text())
base=json.loads((a/'r1-record/A-STATUS.json').read_text())
status={k:base[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','verification')}
status.update(status='ready_for_b',round=2,
    real_system_mechanisms=[
    'Dual-path ECG with load-dependent contact measurements and loss of channels',
    'Intermittent folded interferometry and joint electrode and probe registration',
    'Eccentric carrier deformation with retained history across independent resets',
    'Multiscale ECG conditioning of a moving ventricular surface and accumulated work',
    'Two causal workers, both triangles per panel, subcycle motion limits and replay'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed(jobs['strong_competent_baseline'])),
    r1_winner_on_archive=result('archive')['reward'],
    r1_winner_on_round_2=jobs['r1_winner']['reward'],dev_seed=618433179325,fresh_seed=fresh_seed,
    oracle_rewards=[r['reward'] for r in reps],repeated_metrics_identical=True,
    docker_image=(root/'gate-build.log').read_text().strip().splitlines()[-1],
    frozen_task_digests='results/r2/gate.sha256',
    oracle_runtime_seconds=times,minimum_speed_factor=round(570/max(times),3),
    peak_summed_vmhwm_mib=max(ram),
    binding_accuracy_headroom_percent=[round(min(heads),3),round(max(heads),3)],
    minimum_individual_margin_pct=round(min(individual),3),
    maximum_individual_margin_pct=round(max(individual),3),
    controls={k:dict(reward=jobs[k]['reward'],failed_regimes=len(failed(jobs[k])),passed_checks=jobs[k]['counts']['pass']) for k in controls})
lines=[]
def put(s=''):lines.append(s)
put(f"""# Round 2 engineering report

The unchanged Round 1 winner went from 64/64 and reward 1.0 on the archive to {jobs['r1_winner']['counts']['pass']}/64 and reward 0.0 here. Its only failures were the 36 individual accuracy checks and six pooled checks. The updated oracle passed 64/64 twice on development data and twice on a fresh stream. Scores and physical extrema were identical across each pair. All six negative controls failed.

## System boundary

The two function signatures, calibrated encoder, geometry and 12 × 600 input format remain intact. The task keeps the original three-scale timing descriptor and Fourier embedding in the forward and scoring paths. The reference-relative II clock still drives the 50-frame motion when II is missing. The local upstream pin and license are in PROVENANCE.md. Running prove.py confirmed both extracted methods have identical executable syntax trees to the pinned implementation. The collar, two-path signal electronics, timing of the acquisition, load dynamics and work model are custom engineering extensions. No clinical performance or patient safety claim follows from the phantom.

Each scored profile consists of 40 independent concurrent rigs for 20 ticks. The full evaluation scores 4,800 beats, 34,560,000 potential voltage readings, 307,200 phase-encoded tissue readings and 46,080,000 vertex positions. It also runs two short stress streams in both orders. Each tick is generated only after the previous two worker calls and their scoring have returned. A previous prediction cannot be changed. Reverse replay tests for cross-run state leakage. Separate processes, initialization checks, audit hooks and workspace snapshots protect the submission protocol. They do not provide containment against malicious code running as root.

The rotating collar retains one of seven positions across locked ticks. The folded optical measurements exist only on unlock. An index change simultaneously moves electrode territories and probe vertices, rotates the frame of the lead artifact and loads an eccentric cable. Electrode load persists after movement and through independent rhythm and fixture resets. The voltage buffer adds a delayed channel-specific path before noise and outages. An incorrect commit affects current fields, the next voltage difference and a per-vertex history of dissipated work. The two triangles of each of 168 surface panels must maintain positive orientation relative to rest, in addition to the coefficient, cyclic step and displacement bounds.

The oracle fits the direct and delayed pulses jointly under colored noise. At an unlock it considers the periodic lateral fits for each candidate index, refines competing locations under a Gaussian and uniform mixture and retains the selected index. It propagates a 31-dimensional state with signed cable impulse, uncertainty in translation and viscoelastic loading. It combines the contact-fault hypotheses with the nonlinear projections, recalculating the actual phase as the estimate changes. No test module, seed or hidden calibration is used in the solution.

## Instrument checks

The private mechanism run checks the optical sign using complex planar rotation, the cable impulse, both renderers, identity errors, work on perturbed trajectories, folded ranges and rejection of a panel whose complementary triangle alone has reversed. On the development run, the oracle made one wrong index assignment among 4,800 beats. The first three ticks of each profile supplied the phase and tag ablations. The log below is from results/r2/gate_mechanism/log.

```
{(root/'gate_mechanism/log').read_text().strip()}
```

## Controls

The 13 workspace-edit steps of the successful trial were replayed on the archived starter. The three modules, original Harbor results, reconstruction script and hashes are in a-controls/r1_winner. Replaying the modules on the archive took {result('archive')['resources']['elapsed_sec']:.3f} seconds. The entire metrics object including stress results matches the trial exactly. The new task uses the same submitted files without adaptation.

Each line uses its own disposable, offline ARM64 Docker container. Results are in results/r2/gate_NAME/verifier. A dash means execution stopped at the untouched starter. The six numeric columns are pooled errors in contract order.

| Name | Reward | Passed | Regimes missing accuracy | Seconds | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name,r in jobs.items():
    vals=matrix(r)[0][-1]
    wall=r['resources'].get('elapsed_sec','—')
    put(f"| {name} | {r['reward']} | {r['counts']['pass']}/{r['counts']['total']} | {len(failed(r)) if vals else '—'} | {wall} | "+' | '.join(f'{x:.7g}' for x in (vals or []))+' |' if vals else '| nop | 0.0 | 5/6 | — | — | — | — | — | — | — | — |')
put("""
The competent baseline retains the full optical fit, two-path frontend and joint nonlinear temporal motion update, replacing the contact likelihood with graduated heteroscedastic Huber regression. It passed the pooled position, work and area tests. It failed voltage, voltage change and delay in all six profiles. The equilibrium variant retains the full contact likelihood and models reseating as an isotropic shock of matched average variance. Its only misses were voltage in the pool and all six profiles. This ablation isolates the impact of tracking signed loading at reseating. The static estimator retains collar history and the correct unconditional continuous-state prior. It does not carry forward continuous observation updates. The standalone application returns exactly the oracle metrics via re-exports and fails only the required encoder source boundary. The untouched starter raises NotImplementedError.

## Margins and repeatability
""")
put(f"""The first held-out run scored 1.0 but gave only 14.65% delay margin in the 186-sample profile and 13.08% work margin at 174. I included that run in calibration and froze the revised limits before drawing a new seed. The earlier task snapshot is in results/r2/initial-freeze. Only the profile and pooled ceilings in the contract and scorer changed between these two builds. The first held-out seed is recorded in calibration_seed. Pilot runs include intermediate failures under earlier models, audit placement and limits. In particular importing PyTorch under the submission hook had incorrectly counted framework startup as a subprocess. Framework initialization now precedes the audit hook in both workers. The audit still includes candidate import.

The frozen task uses development seed 618433179325. Seed {fresh_seed} was drawn after the final build and changes the entire latent and observation stream without changing the calibrated hardware bank. The seed substitution in the private driver affects only MASTER_SEED in a disposable copy of regimes.py. Both streams run through the same six acquisition profiles. No validation score enters the estimator. The checks establish repeatability on these streams. Performance on arbitrary other seeds is unguaranteed.

A margin is 100 × (1 − error / ceiling). The two binding values for each axis are its pooled margin and the smallest margin across the six profiles. This is the Round 1 reporting convention. They range from {min(heads):.3f}% to {max(heads):.3f}%. Across every individual check, margins range from {min(individual):.3f}% to {max(individual):.3f}%. Some nonbinding profile margins exceed 24% and none exceed 28%. All pooled ceilings are below the arithmetic means of the corresponding profile ceilings, so either level can independently reject a submission. Integrity, orientation and hard displacement bounds are invariants. Runtime and memory are measured separately below.

| Axis | Pooled ceiling | Dev error | Fresh error | Dev pooled % | Fresh pooled % | Dev tightest % | Fresh tightest % |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for i,k in enumerate(dev['metrics']['pooled']):
    put(f"| {k} | {matrix(dev)[1][-1][i]} | {matrix(dev)[0][-1][i]:.7g} | {matrix(fresh)[0][-1][i]:.7g} | {binding(dev)[i]:.3f} | {binding(fresh)[i]:.3f} | {binding(dev)[6+i]:.3f} | {binding(fresh)[6+i]:.3f} |")
for title,r in [('Development',dev),('Validation',fresh)]:
    put(f"""
### {title} by profile

Cells contain raw error and headroom in percent. Rounding is for presentation.

| tp | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|""")
    for info,row in zip(r['metrics']['regimes'].values(),margins(r)):
        put(f"| {int(info['tp'])} | "+' | '.join(f'{v:.6g} ({h:.2f}%)' for v,h in zip(info['metrics'].values(),row))+' |')
put(f"""
## Resource checks and reproducibility

| Oracle run | Seconds | Speed factor vs 570 s | Sum of VmHWM (MiB) | Memory margin |
|---|---:|---:|---:|---:|""")
for n,wall,mem in zip(['dev1','dev2','fresh1','fresh2'],times,ram):
    put(f'| {n} | {wall:.3f} | {570/wall:.2f}× | {mem:.2f} | {100*(1-mem/2160):.2f}% |')
put(f"""
Across all 9,600 scored beats on the two streams, the largest absolute coefficient was 3.720 or less, the largest excursion was below 17.58 mm, cyclic step stayed below 2.543 mm and both triangles retained positive orientation with minimum dot product above 458 mm⁴.

The slowest run took {max(times):.3f} s and left {570/max(times):.2f}× against the internal clock. The outer timeout is 600 seconds. Peak summed VmHWM was {max(ram):.2f} MiB of 2160 MiB. Both reverse replay differences were zero. The completed oracle runs had zero worker stdout and no audit violations. The launch script applies two CPU cores and all four two-thread environment settings. The test entry point internally defaults to single-threaded libraries. The verifier uses the 4 GiB container budget and runs without network or GPU.

Run python3 check.py here to verify the frozen file digests, public manifest, prior winner equivalence, contract ceilings, margins, rewards and repeat comparisons from saved artifacts. Raw results are in results/r2/gate_*/verifier, the task digest list in results/r2/gate.sha256, the image identity in results/r2/gate-build.log and the archive replay in results/r2/archive. For a new trial from this directory, ./build trial creates the required image and ./verify trial oracle runs the development stream. Supply the validation seed as a third argument to verify with a distinct result name for a validation run. Substitute a control name from a-controls for oracle to exercise that candidate. The archive driver uses the original embedded seeds. All manual launches use disposable named containers with exit traps. The public smoke has a single synthetic interface example and no accuracy distribution.

This handoff is for independent Role B review. The existing B and C reports concern Round 1. This report records Role A Docker measurements only. The earlier A report and controls remain in r1-record.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
