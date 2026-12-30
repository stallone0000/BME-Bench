from check_results import *

main()
timing=['timing-dev','timing-fresh',*confirmatory]
table=[]
for name in timing+oracle+['repeat_capture']+controls:
    d=receipt(name)
    m=d['metrics']
    columns=['—' if m['Pooled'][k] is None else f"{m['Pooled'][k]:.4f}" for k in axes]
    fails=sum(any(m[r][k]>ceilings[r][k] for k in axes) for r in regimes) if m['Pooled']['Voltage'] is not None else '—'
    table.append('| '+' | '.join([name,str(d['reward']),str(d['counts']['pass'])+'/36',str(fails),*columns,
                f'{wall(name):.2f}',str(d['resources']['total_peak_rss_mib'])])+' |')
scores=[]
for name in ['dev1','fresh1',*confirmatory]:
    m=receipt(name)['metrics']
    for r in ['Pooled']+regimes:
        scores.append('| '+' | '.join([name,r]+[f"{m[r][k]:.5f} ({headrooms(name)[r,k]:.2f}%)" for k in axes])+' |')
control_details=[]
for name in controls[:3]:
    m=receipt(name)['metrics']
    for r in regimes:
        control_details.append('| '+' | '.join([name,r]+[f"{m[r][k]:.4f}" for k in axes])+' |')
h=[v for name in oracle for v in headrooms(name).values()]
runtime=1200/max(wall(n) for n in timing)
rss=max(receipt(n)['resources']['total_peak_rss_mib'] for n in oracle+timing+['repeat_capture'])
status=json.loads((base/'r1-archive/A-STATUS.json').read_text())
confirm=headrooms('timing-confirm')
average,margin=aggregate_validation()
outliers={n:[dict(regime=r,axis=k,margin_pct=v) for (r,k),v in headrooms(n).items() if not 15<=v<=24] for n in confirmatory}
for r in ['Pooled']+regimes:
    scores.append('| '+' | '.join(['Validation mean',r]+[f"{average[r][k]:.5f} ({margin[r,k]:.2f}%)" for k in axes])+' |')
status.update(postfreeze_seeds=list(confirmatory.values()),
              postfreeze_rewards={n:receipt(n)['reward'] for n in confirmatory},
              postfreeze_mean_headroom_pct=[min(margin.values()),max(margin.values())],
              postfreeze_outside_band=outliers,confirmation_seed=63617429,confirmation_reward=receipt('timing-confirm')['reward'],
              confirmation_headroom_pct=[min(confirm.values()),max(confirm.values())],
              status="ready_for_b",round=2,cleanup_receipt="runs/r2/cleanup.log",subjects_per_regime=panel_size,commits=20*panel_size,
              real_system_mechanisms=[
                  "Ordered ECG provocation and persistent subject-specific relaxation across five causal commits",
                  "Moving spatial pickups, unknown limb routing, reference imbalance, colored noise, electrode steps and outages",
                  "Post-conditioning anatomical simulator and full decoded latent loss gradients"],
              controls={n:receipt(n)['reward'] for n in controls},oracle_rewards={n:receipt(n)['reward'] for n in oracle},
              headroom_pct=[min(h),max(h)],min_runtime_factor=runtime,oracle_peak_rss_mib=rss,
              timing_seconds={n:wall(n) for n in timing},concurrent_seconds={n:wall(n) for n in oracle},
              concurrent_min_runtime_factor=1200/max(wall(n) for n in oracle),
              repeat_capture_seed=88161507,repeat_capture_headroom_pct=[min(headrooms('repeat_capture').values()),max(headrooms('repeat_capture').values())],repeat_capture_reward=receipt('repeat_capture')['reward'],
              receipts='runs/r2',r1_recovery_reward=receipt('recovery')['reward'],validation_seed=73149286,verifier_timeout_sec=1200,
              dev_seed=4168209,checks=36,manifest='runs/r2/frozen.sha256')
report=f"""# Role A hardening report, Round 2

## Task and source boundary

The single task still calibrates a paced ECG simulator to supervise a latent denoiser on ARM64 CPU. I read the full prior B report before editing and checked the pinned upstream checkout and trainer. See PROVENANCE.md for the private source map. A syntax-tree comparison against the upstream checkout confirms both decoder classes and interlead_constraint_loss. The public engine, plant, decoder, frontal kernel, package initializers and starter trainer match Round 1 byte for byte. The supplied denoising schedule, actual MiniDecoderMSE forward call, Euler voltage dynamics, six parent identities, 16 spectral pairs and all three gradients remain on the scored path. The new acquisition mechanics are synthetic research phantoms. There is no patient data or clinical validation claim.

## Mechanical reproduction

The exact two winning modules are in a-controls/r1_winner/utils. I recovered the initial writes and all subsequent edits from the archived trial transcript. The recovery script and SHA256SUMS are beside the files. The install script copies both files unchanged. The archived replay in runs/r2/recovery/evidence.log reproduced every regime, pooled and boundary value in the winning trial at 40/40 and reward 1.0. In the new task the same modules pass the integrity, interface, replay, physical and gradient checks. Their quantitative errors independently fail in every regime. The cause is testable without changing the trainer or forcing an interface break. Sorting by challenge and fitting a single state to all ten rows loses the paced time course, while treating recorder chest rows as point sources misses respiratory movement and spatial averaging.

The private counterfactual.sh check reverses just segment 10 of enrollment in subject 0 of each regime while holding all recordings and other inputs fixed. The old winner returns exactly the same query voltages both times. These are diagnostic paired differences in µV with no extra score gate. See runs/r2/counterfactual.log.

| Regime | True RMS change | Winner RMS change | Oracle RMS change | Oracle RMS error of change |
|---|---:|---:|---:|---:|
| Cable reseat | 60.174 | 0 | 57.131 | 4.256 |
| Slow front end | 107.044 | 0 | 105.117 | 5.155 |
| Motion dropout | 55.870 | 0 | 59.958 | 6.138 |
| Axis excursion | 80.554 | 0 | 79.527 | 4.292 |

## Coupled system

Each of the {4*panel_size} subjects has five visits and 55 ordered conditioning segments. Each visit contains ten observed states followed by an unrecorded provocation. Four slow response modes have distinct unknown gains and relaxation times shared across visits. They change normalized amplitudes, challenge sensitivities, centers and widths before the nonlinear voltage recursion. The resting state also evolves with correlated and independent innovations. The endpoint response persists into the next panel. The current estimate is copied and used for clean paired challenge readouts and training before any next visit is released. A 5800-double handoff and A → B → A replay cover state isolation. The oracle carries at most 5734 values.

A moving strip has a normalized finite footprint over chest sites before disconnection, in addition to the unknown limb terminal permutation and imbalance of the chest reference. Enrollment fixes the strip offset and cable assignment. Cable reseat emphasizes displacement and swaps, Slow front end emphasizes lag and stronger high-pass distortion, Motion dropout combines larger excursions with lost channels and steps, and Axis excursion amplifies correlated physiological changes. Physical limits and all six error axes apply throughout the actual regimes. The old separate loose boundary thresholds are gone. The outer challenge difference uses an identical query clock to isolate response. A separate decoder instance supplies the reference graph. The input mutation checks run at every visit.

The oracle fits the resting coordinates and eight log response parameters together, carries their joint uncertainty, and recomputes response histories for each proposed relaxation time. It differentiates the moving spatial weights, pole response, paced morphology and jitter. It compares cable layouts against the current forecast and refines plausible assignments with the full acquisition fit. The first pilot exposed an unstable enrollment linearization. Seeding the amplitudes before timing and susceptibility refinement resolved the physical failures. I expanded both development panels from 36 subjects per regime to 72, retaining the initial draws, and corrected a missed cable reversal under a large axis excursion. Both expanded panels passed, but under load their 159.46 and 164.35 second wall times exceeded the initial 150 second target.

## Cohort sizing and calibration

The initial 48-subject freeze passed the development and unseen 90533271 panels, with two Cable reseat margins just above target (24.41% response and 24.49% guidance). The next 48-subject freeze applied a uniform 21% maximum development allowance. It passed the development and unseen 37200847 panels, with five unseen margins outside the requested band (13.19–26.62% overall) and a 152.72 second development wall time. See runs/r2/first-freeze and second-freeze for the original limits and diagnostics.

To reduce sampling variation the scored workload now has 96 subjects per regime. I doubled the corresponding verifier timeout to 1200 seconds, keeping the same 0.625 seconds per scored visit as in Round 1, on two CPUs. The 300 second oracle target includes interpreter startup, replay, training validation and recording results. No subjects were ranked or selected by score. The expanded development panel extends root 4168209 in generation order. The independent panel substitutes only root 73149286. Both passed every check on first exposure, with a maximum 26.16% margin and concurrent wall times of 316.01 and 299.78 seconds under heavy host load. Receipts are retained in runs/r2/expanded.

For the final freeze, limits.py reads only the full development cohort measurement in runs/r2/expanded/dev1. It divides the errors by 0.815 at regime level and 0.825 at pooled level before rounding. I used the earlier validation results to review the spread of headroom and select a single allowance for all regime axes. The held-out cohort was unseen when first run and is replayed after the ceiling revision. No fit, subject, generation rule, training computation or metric changed between the expanded and final runs. A separate post-freeze check in repeat_capture.sh uses seed 88161507 for fresh recorder noise, steps, bursts, baseline, missingness and gradient probes on the same development physiology. It checks repeated measurements within a fixed population. It passed every ceiling, with one supplemental margin below the 15% target. Late error for Cable reseat was {receipt('repeat_capture')['metrics']['Cable reseat']['Late']:.5f} µV against 6.457 µV (14.28%). I retained the common calibration rule and the full result. The supplemental run is listed separately. After freezing all files I ran a completely new population at root 63617429 using confirm.sh. It passed all 36 checks. Ten of the 30 margins were outside the target band, including eight below 15%. I therefore fixed a further three independent validation roots in validation.sh and ran all three on exactly the same task. All four independent post-freeze results are included below. No new panel was used to revise ceilings.

The audit checked all 3840 scored visits in the two populations, plus rate and spatial sensitivity derivatives at representative visits. All six cable orders occurred. The two panels contained 793 and 805 double outages, and 743 and 731 triple outages respectively. See runs/r2/audit.log. The zero-input smoke passed in the final starter image and after installing the oracle.

"""
report+=f"""## Frozen Docker results

These are complete shell times and summed peak RSS in MiB. All runs used the same image, two CPUs, 4 GiB, no network and the requested four thread environment settings. The test shell pins one numerical thread per worker. For serial timing, timing.sh runs one container at a time on the high-capacity CPU cluster (eligible CPU IDs 5–9 and 15–19, Docker quota two cores). It records cpu.max, effective affinity, CPU usage and wall time. The slowest of these timed oracle runs took {1200/runtime:.3f} s, leaving {runtime:.2f}× under 1200 s. In the unrestricted-affinity concurrent stress runs the slowest took {max(wall(n) for n in oracle):.3f} s ({1200/max(wall(n) for n in oracle):.2f}×). These contended runs did not all reach 4×. All core and control receipts are retained. Peak oracle RSS was {rss:.2f} MiB under the 3072 MiB cap. Each pair reproduced every per-subject and aggregate value exactly. Each pooled ceiling is strictly below the mean of its four regime ceilings.

| Run | Reward | Checks | Failed regimes | Voltage | Slew | Response | Late | Outage | Guidance | Seconds | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

The strong comparator fits individual response gains with population time constants. It retains the complete joint morphology covariance, intervention history, timing, artifact handling, moving spatial footprints, cable search and exact trainer. The static comparator holds the full calibrated enrollment endpoint. The standalone control retains the calibration and physical losses but decodes via a differentiable interpolation and feature map. The missing decoder call fails the hook. The untouched starter fails numerical loss checks. Training failures have no waveform aggregates.

| Control | Scope | Voltage | Slew | Response | Late | Outage | Guidance |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(control_details)}

## Oracle margins

Parentheses give 100 × (1 − error / ceiling) before rounding. Voltage, Response, Late and Outage are in µV, Slew in mV/s and Guidance in percent. Across the development and validation replays all 60 comparisons lie between {min(h):.2f}% and {max(h):.2f}%. The four post-freeze populations give 384 independent subjects in each regime. The 30 validation means span {min(margin.values()):.2f}% to {max(margin.values()):.2f}% headroom. Individual populations vary more. Of the 120 independent seed-level comparisons, {sum(map(len,outliers.values()))} fall outside 15–24%. Their full range is {min(min(headrooms(n).values()) for n in confirmatory):.2f}% to {max(max(headrooms(n).values()) for n in confirmatory):.2f}%. The means characterize expected performance. No individual result is replaced by a mean for scoring. See A-STATUS.json for the per-seed exceptions.

| Panel | Scope | Voltage | Slew | Response | Late | Outage | Guidance |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(scores)}

## Cleanup

After verification I removed the Round 2 tag and verified that no verification containers remained. See runs/r2/cleanup.log.

## Reproduction

From this authoring directory run `./verify.sh build`, `./repeat_capture.sh`, `./counterfactual.sh`, `./smoke.sh`, `./prove_recovery.sh`, `./audit_round2.sh` and `./verify.sh dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop`. Run `./timing.sh`, `./confirm.sh` and `./validation.sh` separately when other controls are finished. Run `python3 check_results.py` for independent reconstruction, threshold, seed-only diff, determinism, resource and digest checks. The image tag is `bmebench-a-{base.name}:r2`. Remove it with `docker rmi -f` after testing. Pilot receipts are separate from the frozen runs in runs/r2. Earlier B and C reports refer to Round 1. The public manifest in PUBLIC-HANDOFF.md covers all 13 agent-visible files.
"""
(base/'A-REPORT.md').write_text(report)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
