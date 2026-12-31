from check import *
import subprocess
subprocess.run([sys.executable,'integrity.py'],check=True)
subprocess.run([sys.executable,'check.py'],check=True)
status=json.loads(Path('initial/A-STATUS.json').read_text())
seed=int(Path('validation.seed').read_text())
metrics=result('dev1')['thresholds']
hs=[x for run in oracles for v in headrooms(run).values() for x in v]
wall_max=max(map(wall,oracles))
controls_by_id={'r0_winner':'winner',**{c:c for c in controls[1:]}}
report=f"""# Role A · Round 1 · current exposure grounding

## What changed

One paired radiography inference task retains the original two extension signatures and the upstream visual attention, sentence attention and covariance readers. The source trace is in PROVENANCE.md. The task uses synthetic projection data on the CPU. It does not reproduce a training run or validate clinical performance.

* The archive estimates a site-specific detector frame. Parallax now depends on insert thickness and position. Fitting only a spatial displacement leaves a systematic report-only covariance error.
* In each run, a common displacement and gain affect the current image. An independently incomplete reference can either add or cancel a convincing opacity. Unreported opacities, soft-tissue bias, residual ribs, devices, mottle and independent per-exposure errors complicate the separation. Only current support and pre-packet-gain attenuation count.
* The parent sends the archive and held-out reports first, then commits each packet before revealing the next. Each site has 96 archive studies, 256 report-only studies and four simultaneous packets of 64 studies. Replaying site one checks deterministic decoded predictions after all 18 sites. The assay is causal at packet granularity. An archive-content cache is permitted.
* Each real slot has unit total association capacity across sentences with a 0.0001 tolerance. The empty slot is unconstrained. This prevents reuse of a slot's attenuation. It does not establish unique physical identity for two identical slots. The grader independently decodes the submissions. Its process separation in a shared container is intended for ordinary submissions and provides no malicious-code isolation guarantee.

The six regimes stress bilateral registration, subtraction bias, devices, unrelated opacities, elongated findings and combined adverse conditions. Each averages three sites. All see packet changes. Every axis has a pooled and a maximum-regime ceiling. Support competes with false attribution. Redistribution of weight and slot mass affects summed field fidelity while the conditional contrast and spatial scores still evaluate supported rows at low confidence. The covariance check has no access to the paired cohort.

## Reference and controls

The reference uses archive peak assignment, robust nonlinear fits and a position and peak dependent transfer model. It profiles signed reference contamination against shifted current templates across each packet. A robust local fit resolves both exposures jointly, updates competing rows, estimates support and pools the current response. It emits spatial logits in a quadratic basis and sentence-to-slot logits, with detector-ordered slots. No grading data or labels are used by the solution.

The winning implementation was recovered from the recorded Harbor trial ending in HwTcLR4. In r1, compare_winner.py checks the nine edit blocks recovered from trajectory.json against the actual shell commands in codex.txt. Running bash replay applies these changes to archived starters and compares all three files byte for byte with a-controls/r0_winner. recovery.log records their hashes. The control copies them unchanged. The trial did not export a separate workspace snapshot.

The strong control shares the reference's archive calibration, FFT packet registration, gain and mixture estimation. It subtracts an expected reference, suppresses ribs, searches locally and fits each current row with robust regularized Gauss–Newton updates and signal-based support. The static control uses calibrated report predictions with prevalence 0.75. The standalone control runs the full solution and smoke outside the expected workspace. Nop leaves the stubs unchanged.

| Control | Reward | Passed | Failed regime ceilings | Verification wall s |
|---|---:|---:|---:|---:|
"""
for name,run in controls_by_id.items():
    r=result(run)
    n=str(sum(bool(v) for v in failed(run).values()))+'/6' if r['regimes'] else 'No forecast'
    report+=f"| {name} | {r['reward']} | {r['counts']['pass']}/{r['counts']['total']} | {n} | {wall(run):.2f} |\n"
report+="""
The two interface controls fail on the unimplemented workspace forecast. All three scoring controls pass the integrity, replay and resource checks. The following entries identify failed per-regime metrics by name.

| Regime | Recovered winner | Strong control |
|---|---|---|
"""
for k,v in failed('winner').items():
    report+=f"| {k} | {', '.join(v) or 'None'} | {', '.join(failed('strong_competent_baseline')[k]) or 'None'} |\n"
report+="""
| Metric | Winner pooled / max | Strong pooled / max | Static pooled / max |
|---|---:|---:|---:|
"""
for k in metrics:
    report+=f"| {k} | "+" | ".join(" / ".join(f"{x:.5f}" for x in values(run)[k]) for run in controls[:3])+" |\n"
report+=f"""
## Frozen evaluation

The development root is 8712293. The validation root {seed} was sampled after storing frozen.sha256 and building the final image. Only the root seed changes inside a temporary verifier copy. This generates new site models and studies. Early calibration, pilot and superseded runs are excluded from the results below.

| Run | Score | Checks | Wall s | Combined peak MiB | SHA-256 of site and regime metrics |
|---|---:|---:|---:|---:|---|
"""
for run in oracles:
    r=result(run)
    report+=f"| {run} | {r['reward']} | {r['counts']['pass']}/{r['counts']['total']} | {wall(run):.3f} | {r['combined_peak_mib']} | {digest(run)} |\n"
report+=f"""
All timings use the shell wall time for tests/test.sh. The slowest leaves {575/wall_max:.2f}× against the 575 s inner limit and {600/wall_max:.2f}× against the 600 s outer limit. The harness also records internal elapsed time, worker peak and cgroup memory. Within each pair the unrounded per-site metrics agree exactly. The two suites have different hashes.

Headroom is 100 × (1 − measured / limit) with no rounding before comparison. Observed range across all 12 gates on both seeds is {min(hs):.2f}% to {max(hs):.2f}%.

| Metric | Gate | Limit | Dev value | Margin | Fresh value | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for k,limits in metrics.items():
    for i,(gate,limit) in enumerate(limits.items()):
        report+=f"| {k} | {gate} | {limit:.3f} | "+" | ".join(f"{values(run)[k][i]:.6f} | {headrooms(run)[k][i]:.2f}%" for run in ['dev1','fresh1'])+" |\n"
report+="""
## Reproduction and boundaries

The private r1 directory contains frozen.sha256, validation.seed, build.log, the run script and each run's log and JSON. Build the task environment with the exact tag bmebench-a-bme-289-ieeejbhi-improving-medical-visual:r1. From r1, run ./run dev1 oracle and ./run dev2 oracle. For fresh1 and fresh2 pass the contents of validation.seed as the third argument. Use ./run winner r0_winner for the archived winner. Use the corresponding control directory name as both arguments for the other controls. The runner uses a fresh offline ARM64 container with two CPUs, all four thread caps set to two, no GPU and 3 GiB memory with no extra swap. A copied verifier runs in /tests. The controls and solution are private read-only mounts in these authoring runs.

An additional Docker check in reader_check compares the public and private operators on valid features. It verifies permutation of sentence order and conservation of support and total mass, then verifies rejection of multiple full allocations to one real slot. See readers.log.

Run python3 check.py to verify rewards, all margins, per-regime discrimination, timing and metric hashes. Run python3 integrity.py for the source checks and numeric limit parity. The public handoff contains the public hashes only. These results establish discrimination against the listed strategies on this phantom. They do not establish a solve rate for a new agent or performance on clinical data. Prior B and C reports cover Round 0 only.
"""
Path('../A-REPORT.md').write_text(report)
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,
              strong_baseline_failed_regimes=sum(bool(x) for x in failed('strong_competent_baseline').values()),
              controls={k:result(v)['reward'] for k,v in controls_by_id.items()},
              oracle_rewards={k:result(k)['reward'] for k in oracles},
              development_seed=8712293,validation_seed=seed,regimes=6,sites_per_regime=3,
              oracle_headroom_percent=[min(hs),max(hs)],slowest_test_wall_sec=wall_max,
              runtime_factor_inner=575/wall_max,runtime_factor_outer=600/wall_max,
              evidence='r1/',metric_replay_exact=True)
status['real_system_mechanisms']+=['depth-dependent projection parallax','packet-causal separation of incomplete prior and current exposures','visual slot capacity conservation']
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
