"""Produce the private Round 1 report from frozen Docker results."""
from audit import *
audit()
seed=int((evidence/'validation.seed').read_text())
results={name:read(name) for name in runs+controls+['r0_serial']}
winner='r0_winner' if results['r0_winner']['metrics'] else 'r0_serial'
timing=('The original two-thread winner also completed all 96 studies.' if winner=='r0_winner' else
        'The original two-thread winner passed preflight and hit the 480 s batch timeout. The accuracy table uses the completed single-BLAS-worker replay. Both runs scored 0.0.')
oracle=[results[x] for x in runs]
maximum=max(r['elapsed_sec'] for r in oracle)
pipeline=max(r['metrics']['pipeline_elapsed_sec'] for r in oracle)
ram=max(map(peak,runs))
dev,valid=[results[n]['metrics'] for n in ['dev1','holdout1']]
def failures(name):
    return [len(violations(r)) for r in results[name]['metrics'].get("regimes",[])]
n='strong_competent_baseline'
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T07_NRE',stack='neuro-signal',
    gpu_required=False,commit_sha=json.loads((a/'seed_spec.json').read_text())['head_sha'],
    real_system_mechanisms=['curved fiber activating function and balanced steering',
        'strength-duration and contact calibration','intermittent spike-template reassignment',
        'differential recording artifact and paired monitor faults','branch recruitment and normalized selectivity'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(x>0 for x in failures(n)),
    strong_baseline_multi_axis_failed_regimes=sum(x>=2 for x in failures(n)),
    controls={k:dict(reward=results[k]['reward'],failed_axes_by_regime=failures(winner if k=='r0_winner' else k)) for k in controls},
    docker_oracle_reward=1.,docker_nop_reward=0.,r0_winner_reward=results['r0_winner']['reward'],r0_accuracy_run=winner,r0_serial_reward=results['r0_serial']['reward'],
    oracle_runs={k:results[k]['counts']['pass'] for k in runs},regimes=6,
    replicated_preparations_per_regime=16,dev_seed=718031,fresh_seed=seed,
    dev_headroom_pct=dev['headroom_pct'],independent_headroom_pct=valid['headroom_pct'],
    headroom_exceptions=[],all_margins_in_target=True,max_oracle_verify_sec=maximum,
    max_oracle_cgroup_mib=round(ram,2),min_verifier_runtime_margin=round(600/maximum,2),
    min_pipeline_runtime_margin=round(480/pipeline,2), evidence='r1/',verifier='Docker')
out=[f"""# Role A · Round 1

**Ready for independent review.** Both full dev runs and both fresh-seed runs scored 1.0. Each run passed 124 checks. All five controls scored zero. The archived winner and staged baseline both produced valid models that failed the quantitative gates. {timing}

## Changes to the inverse study

The two functions, fixed runner and physical output interface remain compatible with the archived release. The pinned source, license, exact locations and scope are in `PROVENANCE.md`. The simulator retains the 4×5 cuff, pose banks, curved paths, cosine taper, smoothed arc-length gradients, superposition before the segmented absolute peak, biphasic current balance, strength-duration model, branch recruitment and normalized selectivity. These are synthetic offline phantoms. The new measurement laws and acceptance levels have no clinical validation.

In each epoch the first 24 sweeps use verified unit identities. Each later 24-sweep block can give a different bijection inside each six-member template pool. A coherent differential artifact has a new waveform and fiber sensitivity in each epoch. Its width dependence can mimic a change in chronaxie. The paired monitor reads only differences of delivery errors and has its own dropout and outliers. Missing tracks, directional single-spike errors, burst errors and variable cuff coupling are retained. Neither anatomical ordering nor the correct attribution can be inferred from recording slot alone.

The scorer evaluates six regimes × sixteen preparations. Each has three epochs, 72 fibers and 96 measured sweeps per epoch. Clean responses on 48 hidden test patterns per epoch determine all scores. Miss and False now integrate exact disagreement lengths over a log-uniform current ramp. Shifting thresholds in one direction trades missed activation against false activation. The discrete branch curves retain the true selectivity mask. Pooled rates are separate. Every regime also has to meet both 2:1 priority limits and the three other limits. Two CPU cores, an RSS gate, a 120 s probe cap, a 480 s batch cap and a 600 s total cap bound computation. All calibration data are available offline.

## Reference and adversaries

The private reference uses the verified block for initial fiber levels. It alternates whole-track linear assignment, weighted rank-one interference estimation, and joint robust field, fiber and offset updates. Paired differences contribute residual-weighted terms to the offset block. The exact segmented peaks feed the second-stage fiber refit. The reference receives no generator state or regime labels.

The winning implementation is in `a-controls/r0_winner/`. The trial retained a command log. No final workspace snapshot was available. `r1/recover.py` extracts the effective edits from the original completed command records. `r1/edits.sh` applied to the archived starter reconstructs the three files. Temporary diagnostics reverted in the trajectory are excluded. The first three original preparations reproduced all 15 logged values at seven decimal places. See `r1/replay_check.log` for hashes. The old fit assumes persistent row identity and a single offset per sweep. Its robust point weights and alternate pose retries cannot explain the new persistent track errors.

The strong baseline uses the new track assignment, robust joint field and fiber fit, pose checks, monitor terms and conditional refit. It estimates the differential interference in one separate robust stage with 36 weighted updates and freezes it during recalibration. This is a practical staged alternative to repeatedly separating the modes. The static control uses nominal fields and a robust strength-duration grid. The independent nominal-bank script replaces the runner and fails the immutable-code gate. The untouched starter fails the implementation probe.

For the supplemental `r0_serial` check, `serial-check.sh` compares the installed solver files byte for byte and runs the full frozen verifier. The Docker CPU limit and four thread variables stay at two. A private Python startup module limits BLAS to one worker via threadpoolctl, matching the reference field fit and avoiding contention on this shared host. This only applies to the supplemental run. No changes were made to the solver, verifier, inputs, timeout or limits for that replay.

| Candidate | Reward | Checks passed | Failed axes per regime in generator order | Seconds |
|---|---:|---:|---|---:|"""]
for k,r in results.items():
    counts=r['counts']
    out.append(f"| {k} | {r['reward']} | {counts['pass']}/{counts['total']} | {', '.join(map(str,failures(k))) or 'no scored batch'} | {r['elapsed_sec']:.3f} |")
out.append("""
## Unrounded gates and measured outcomes

Values shown below are rounded for display. Each headroom percentage is 100 × (1 − value / limit). The worst activation rows use the two stated priorities.

| Gate | Limit | Dev | Margin | Fresh | Margin | Winner | Staged |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k,l in lim.items():
    out.append(f"| {k} | {l:.6f} | {dev['aggregate'][k]:.8f} | {dev['headroom_pct'][k]:.2f}% | {valid['aggregate'][k]:.8f} | {valid['headroom_pct'][k]:.2f}% | {results[winner]['metrics']['aggregate'][k]:.8f} | {results[n]['metrics']['aggregate'][k]:.8f} |")
out.append(f"""
## Reproduction and validation

The largest oracle verifier time was {maximum:.3f} s ({600/maximum:.2f}× margin). The largest oracle pipeline time was {pipeline:.3f} s ({480/pipeline:.2f}×). Maximum oracle cgroup peak was {ram:.2f} MiB. The per-preparation records and unrounded regime means matched on repeats. Logs are in `r1/<name>.log` with complete JSON companions.

The initial monitor-free pilot showed confounding of width and delivery errors. A pilot with independent paired measurements substantially reduced the error. Under direct single-rate regime gates, pilot seed 78567660 passed but the worst false margin was 10.99%. Reinstating the two pre-existing priority gates retained both operating constraints while reducing sampling sensitivity. Pilot seed 25935040 passed with 24.41% worst drive headroom. The final worst drive ceiling was reduced from 0.00389 to 0.00380. Both pilot seeds are calibration evidence only. The directories first-freeze and second-freeze preserve the earlier reports and limits. The two obsolete winner runs were stopped when the scoring rules changed and contribute no results. The earlier control runs were superseded when their gates changed.

The final development base is 718031. The fresh base {seed} was randomly drawn after freezing the task files. The alternate run changes only the default generation seed in a temporary copy. Each batch has 96 distinct seeds, using base + 1000 × regime index + 37 × preparation index. `r1/frozen.sha256` covers the full task. `audit.py` checks hashes, the contract limits, per-preparation and regime aggregation, controls, repeatability, runtime and full-precision margins. `check.sh` runs the smoke checks and independent source, generator and loss cross-checks. See `r1/crosscheck.log`. The public smoke remains one tiny arbitrary interface fixture. `handoff.py` checks anonymity and the installed task schema.

Build the environment as `bmebench-a-{a.name}:r1`. From this private directory use `./run.sh oracle dev1`, `./run.sh oracle holdout1 {seed}`, then repeat with the suffix 2. For controls use `./run.sh NAME NAME`. The Docker wrapper confines runs to two CPUs, sets all four thread counts to two, disables networking and removes the named container on exit. Run `python3 -B audit.py` from this directory. Earlier Role B and C records refer to Round 0. No new blind review or Harbor solver trial is claimed.
""")
(a/'A-REPORT.md').write_text('\n'.join(out))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
