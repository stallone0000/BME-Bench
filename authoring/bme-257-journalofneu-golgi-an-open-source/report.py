"""Render the private handoff only after validation succeeds."""
from audit import a, t, seed, audit, lim, limits, old, read, peak, controls, runs, violations, axes, costs
import json
import hashlib

audit()
spec = json.loads((a / 'seed_spec.json').read_text())
dev, _, stress, _, fresh, _ = [read(run)['metrics'] for run in runs]
strong = read(controls[-1])['metrics']
failures = [violations(r) for r in strong['regimes']]
text = ["""# Role A repair and validation

The release runs the two required calibration stages on the supplied CPU image. The original independent verifier now scores the oracle 105/105 with reward 1.0 before any limit changes. Its original review result was 87/105. The results below use the stricter release limits.

## What changed

The old diameter law imposed an absolute population scale on a weakly identified combination of fiber strength, time constant and width-dependent sweep offset. Both stages now have zero population penalties. Each preparation starts at its own median width and the median observed log dose per fiber after the width correction. No diameter law enters either stage. A fiber with no observations gets the geometric midpoint of the public rheobase bounds as a finite fallback.

The fit tracks the largest absolute drive site and assembles a joint Gauss–Newton system over field mixtures, log gains, log fiber parameters and sweep offsets. The sweep penalty falls to zero at iteration index 10. Each epoch still has exactly centered offsets up to rounding. Damping on increments stabilizes singular directions. The final residual weights use the median absolute deviation of finite residuals and decay rapidly for severe attribution errors. A centered two-parameter regression refits each fiber at the exact segmented peak and retains its time constant if pulse width gives no slope information.

A separate calibration batch (base 39172810) exposed a local minimum in the coupled drift regime. One session locked onto the wrong combination of banks. The fit now compares the current mixture with each pure bank partway through estimation. The comparison removes the median common offset per sweep and uses only observed calibration readings. This same pose check and the bounded gain projection are in the Huber control. The pilot and corrected batch results are preserved as `repair/calibration.json` and `repair/pose.json`.

## Real execution and contract audit

For every preparation, the unchanged runner calls the upstream-derived taper and spatial derivatives along each curved path, calls the fitted field stage, recomputes segmented peaks, and passes those peaks to the fiber stage. Four displaced banks of 20 contacts are superposed before the peak across both pulse phases. The reduced dose model connects the field to recruitment on independent bipolar, guarded and distributed test stimuli. This is a sampled-field steering model. It makes no clinical efficacy claim and requires no full FEM or propagating axon simulation.

The published contract fixes the coordinate origin and orientation, bank and contact ordering, within-path arc length, smoothing and gradient boundaries, eligible nodes, drive floor, gain and mixture gauges, pulse polarity and reversal, ties, width and current units, and masking before scoring. Epochs have no interpolation or causal lag. The activation predicate precedes threshold clipping. Curve error uses the true branch mask and the specified zero-denominator rule. Each preparation has equal weight. Miss and false use separate priorities for the worst-regime checks.

The independent grader computes branch statistics separately. The private Docker cross-check compares those outputs with both the shipped branch module and the pinned upstream implementation. It also forms each waveform potential before taking derivatives as an independent ordering check. Its log follows.

~~~""", (a/'repair/crosscheck.log').read_text().strip(), '~~~', '''
## Verification design

The verifier, shell wrapper, generator, original seeds, independent reference physics, metric formulas and checks are unchanged. The only edit to the hidden files is the numerical limits table. Nine ceilings were tightened and pooled curve was retained. The audit compares the hidden generator outside that table byte for byte with the archived reviewer version, checks both other file digests and checks the public table. The original limits and replay are in `repair/b-original/` and `repair/original.json`.
''']
fresh_seed = int((a/'repair/fresh-seed.txt').read_text())
assert fresh_seed == int(spec['head_sha'][-8:],16)
text += [f"""The development batch uses base 20260700. The stress batch uses {seed}, the first eight hex digits of the pinned SHA. It passed all checks before final calibration, with 29.75% headroom for worst drive. That prompted a final tightening of the worst drive, threshold and curve limits and the activation limits. The six-decimal drive ceiling lies in the small overlap of the target bands for development and stress. The final independent batch uses {fresh_seed}, the last eight hex digits, first run after locking the files in `repair/lock.sha256`. All three runs use the same 12 regimes with six preparations each. Only the default base seed changes in an ephemeral container copy for the two additional suites. The original probe seeds are retained. No test-seed or generator parameters enter the solution.

## Continuous results

Each cell gives error and percentage headroom computed as 100 × (1 − error / limit). Comparisons use the full values. Worst miss and false refer to priority risks.

| Metric | Original cap | Release cap | Development | Stress | Independent |
|---|---:|---:|---:|---:|---:|"""]
for k,v in lim.items():
    cells = [f"{m['aggregate'][k]:.8f} ({100*(1-m['aggregate'][k]/v):.3f}%)" for m in (dev,stress,fresh)]
    text.append(f"| {k} | {limits(old)[k]:.5f} | {v:.6f} | " + " | ".join(cells) + " |")

text += ["""
## Discrete checks and resources

Every successful run passed 9 interface and execution-path checks, 2 execution and resource checks, 72 preparation checks, 12 regime checks and 10 numerical limits. Repeated runs give identical unrounded aggregate and per-regime values. Docker ran offline on ARM64 under a 3 GiB memory and swap cap, two CPUs and two-thread library settings. The joint solve scopes BLAS to one thread. The verifier timeout is 600 seconds.

| Docker run | Pass / total | Reward | Seconds | Timeout factor | Peak cgroup MiB |
|---|---:|---:|---:|---:|---:|"""]
for run in runs + controls:
    d = read(run)
    text.append(f"| {run} | {d['counts']['pass']} / {d['counts']['total']} | {d['reward']} | {d['elapsed_sec']:.3f} | {600/d['elapsed_sec']:.1f}× | {peak(run):.1f} |")
text += [f"""
## Control discrimination

The untouched starter raises at the first missing function. The standalone estimator bypasses the runner and fails the runner digest. The static control assumes equal bank weights and unit gains, then fits a width grid by absolute residuals. The strong control uses the same study initialization, joint field and fiber Jacobian, pose comparison, zero-sum projection and final conditional fit with 26 joint iterations and MAD-scaled Huber weights at 1.345. It has no diameter anchor or permanent offset shrinkage. Both numerical controls pass all 72 output checks. The Huber control violates at least one regime limit in {sum(bool(f) for f in failures)} regimes and at least two in {sum(len(f)>=2 for f in failures)} regimes.

| Metric | Static | Huber | Limit |
|---|---:|---:|---:|"""]
for k,v in lim.items():
    text.append(f"| {k} | {read(controls[2])['metrics']['aggregate'][k]:.8f} | {strong['aggregate'][k]:.8f} | {v:.6f} |")
text += ["""
The next table gives unrounded-comparison outcomes for the strong control. Values shown are rounded for display.

| Regime | Drive | Threshold | Miss risk | False risk | Curve | Exceeded |
|---|---:|---:|---:|---:|---:|---|"""]
for row,failed in zip(strong['regimes'], failures):
    text.append('| '+row['name']+' | '+' | '.join(f"{row[k]:.7f}" for k in costs)+' | '+(', '.join(failed) or 'none')+' |')
text += ["""
## Reproduction

Build the environment using the required dev tag, then run `check.sh` in this directory. Use `./run.sh oracle dev1` and repeat with dev2. Supply the numeric base as a third argument for stress1, stress2, fresh1 and fresh2. For each private control use its directory name as both arguments. The harness stores complete verifier JSON and cgroup readings in `repair/`. Run `python3 -B audit.py` to check consistency and `python3 -B handoff.py` to validate the public manifest in the Harbor environment. The historical Role B report records the original Harbor result. These repair measurements use the Docker test entry point directly."""]
(a/'A-REPORT.md').write_text('\n'.join(text)+'\n')
status = dict(status='ready_for_b', task_id=spec['task_id'], subdomain=spec['subdomain'], stack=spec['stack'],
              gpu_required=False, repo_url=spec['repo_url'], commit_sha=spec['head_sha'],
              real_system_mechanisms=['multicontact extracellular field superposition',
                                      'tapered curved-fiber activation drive',
                                      'joint electrode and strength-duration inference',
                                      'branch recruitment and selectivity'],
              wrong_controls_failed=len(controls), strong_baseline_failed_regimes=sum(bool(f) for f in failures),
              strong_baseline_multi_axis_failed_regimes=sum(len(f)>=2 for f in failures),
              docker_oracle_reward=1.0, docker_nop_reward=0.0,
              oracle_runs={run:read(run)['counts']['pass'] for run in runs},
              max_oracle_verify_sec=max(read(n)['elapsed_sec'] for n in runs),
              max_oracle_cgroup_mib=round(max(map(peak,runs)),2),
              independent_headroom_pct=fresh['headroom_pct'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
