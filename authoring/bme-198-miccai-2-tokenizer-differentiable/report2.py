from certify2 import *
lines=[]
def add(line=''):
    lines.append(line)
add("""# Role A · Round 2 · Differentiable CT token memory

The task remains a single offline T11_BHI integration task in the neuro-signal ARM64 stack. I read the preceding B report in full before changing the task. The Round 1 package in easy-pool is unchanged. The source mapping, revision and engineering additions are in PROVENANCE.md. The upstream MIT license is preserved byte for byte in tests/NOTICE outside the solver view.

## What changed

The recovered submission fits a shared sparse rule with continuous and discrete refinements and seven linear moment conditions. It has the same function signatures and extension prefixes in both rounds. The new system introduces two linked physical effects.

* After the upstream spatial and temporal attention, differentiable selection and disjoint average pooling, each raw trajectory drives a delayed exchange compartment. A finite-capacity register traps exposure irreversibly. The current key combines instantaneous attenuation, peak and accumulated exposure. The query response now includes retained exposure itself. A seventh readout test sends cotangents only from the delayed frame after clearance. It still sees the arterial frame through the state. All five leaf gradients flow through the actual fixed packer. An independent formulation tracks remaining capacity.
* The fine memory must preserve the centroid and four means plus nine signed moments of enhancement about the baseline axes. These products are taken **after** mixing each pair of sites. Moving a small bright region while preserving mean attenuation changes these moments. The 48 retained endpoints, 24 shared mixture ratios, overlapping pooling hierarchy and three phase-shared mass blocks make chronology, location and sensitivity compete. Calibration sees the full study. Causality applies to the register updates only.

The hidden workload has two studies per regime covering arterial washout, progressive delayed enhancement, skewed scale gates near the lung base, calcification and metal, extreme slice spacing and noisy renal excretion. Each repeated acquisition has a shared set of oblique and axial probes. Noise, orientation, gain and gate perturbations use a separate seed stream for each study. All five pooled means and all five worst-case limits are conjunctive. Every individual study must satisfy the latter, hence so must the worse study in each regime. The smoke example exercises shapes only.

## Oracle

The solve script installs a CPU optimizer and covariance readout in the two extension regions. The optimizer backpropagates through the compartment dynamics and the raw spatial products. It searches multiple initial partitions, proposes changes to the sparse endpoints, then jointly fits concentrations and masses with augmented multipliers. A damped projection uses the full nonlinear constraint Jacobian. It checks feasibility after projection and can try another face. It puts extra weight on the most stressed study budgets when necessary. No files, study IDs, random global state or verifier outputs enter calibration. The private audit compares directional derivatives against finite differences. The readout audit checks the gradients of both implementations.

## Frozen quality measurements

Margins below are 100 × (1 − measured error / limit) in percent, calculated before rounding. The worst column is the maximum over all six regime maxima. No case averaging is used to relax a worst limit.
""")
for seed in seeds:
    d=runs[seed+'-proof']
    ms=d['summary_metrics']
    add(f"### {seed} · seed {741235 if seed=='dev' else status['fresh_seed']}\n")
    add('| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for k,v in ref.items():
        row=[k]
        for key in ('pooled','worst'):
            val=ms[key][k]
            row.extend([f'{val:.8f}',f'{v[key]:.5f}',f'{100*(1-val/v[key]):.3f}%'])
        add('| '+' | '.join(row)+' |')
    add()
add('## Docker verification\n')
add('| Oracle run | Checks | Reward | Seconds | Time factor | MiB peak RSS | Largest moment error |')
add('|---|---:|---:|---:|---:|---:|---:|')
for label,d in runs.items():
    seconds=times[label]
    label={'dev-proof':'dev-final','dev-repeat':'dev-cross'}.get(label,label)
    add(f"| {label} | 43/43 | 1.0 | {seconds:.3f} | {600/seconds:.2f}× | {d['summary_metrics']['peak_rss_mib']:.2f} | {max(cons(d)):.3e} |")
add("""
Each run also passes the interleaved repeat with scrambled RNGs. The two independent Docker runs on each seed have identical study errors and moment residuals at full JSON precision. The time factor uses the complete verifier clock and the published 600 second budget.

| Control | Passed | Reward | Failed regimes by quality | Failed conservation studies |
|---|---:|---:|---:|---:|""")
for k,d in bad.items():
    measured=len(cons(d))==12
    add(f"| {k} | {d['counts']['pass']}/43 | 0.0 | {len(set(fails(d,lim))) if measured else 'no submission'} | {d['families']['conservation']['fail'] if measured else 'no submission'} |")
add(f"""
The recovered winner is pinned in a-controls/r1_winner by SHA-256 and replayable from the completed command log. It scored {archive['reward']:.1f} on the archived verifier. Its maximum residual over all 84 original constraints on the new workload was {max(linear):.4e}. Each of the 12 studies failed a new moment condition. The per-study maximum residuals range from {min(cons(winner)):.4e} to {max(cons(winner)):.4e} against 2e−8. The solver passes all seven differentiable readout cases.

The strong control uses the full kinetics, all five losses, four independent hierarchical support searches, augmented multipliers, a Newton projection and the exact readout. Its largest moment residual is {max(cons(strong)):.3e}. Its pooled enhancement error is {strong['summary_metrics']['pooled']['enhancement_curve']:.8f}, worst {strong['summary_metrics']['worst']['enhancement_curve']:.8f}. It exceeds the study ceiling in {len(fails(strong,lim))} studies in {len(reg)} regimes. The static control optimizes a phase-average rule. The standalone predictor verifies its dense Jacobian against autograd but supplies no library implementation. The untouched starter supplies neither function.
""")
add(f"""
## Reproduction and limitations

Rebuild with `docker build -t bmebench-a-{base.name}:r2 tasks/{base.name}/environment` from the project root. Use the following commands in this authoring directory. The wrappers use named disposable containers, no network, two CPUs, 3 GiB and all four requested thread variables at 2. The validation mount changes only the seed. The hash manifest is logs/r2/locked.sha256.

```sh
./verify.sh dev-final dev-cross validation-proof validation-repeat
./verify.sh nop standalone_bypass decoupled_or_static strong_competent_baseline
./paired2.sh archive-blas r1_winner
python3 certify2.py
```

The paired winner comparison uses identical solver files. Initial two-worker BLAS replays hit the wall limit under host contention. They are excluded from the numerical evidence. For these paired replays a private launcher imports NumPy and SciPy and limits BLAS to one worker inside the two-CPU allowance, then executes the intact verifier via runpy with the same 600 second timeout. No solver or grader edits are applied during replay. The archived and updated readers and tests are selected by the Docker mounts. The archived replay took {archive['summary_metrics']['elapsed_sec']:.3f} s and the updated replay {winner['summary_metrics']['elapsed_sec']:.3f} s. The largest difference from the original winning trial over all ten aggregate errors was {replay_delta:.3e}. The default two-thread settings remain in the delivered image and test shell.

The initial development fit could miss a spatial constraint. The new projection checks feasibility and retries alternate supports. An intermediate draw passed the binary checks but its minimum continuous margin was 14.48%. A subsequent calibration draw gave several worst margins over 24%. The final release tightens the quality limits, includes a minimax refinement on high-risk studies and uses an additional unseen seed generated after the final build. Earlier development runs in logs/r2 are separate from the frozen proof. These observations concern synthetic workloads on this machine. Runtime varies with host load, and no patient outcomes are inferred.

PUBLIC-HANDOFF.md freezes the solver view. The release checker scans for source identifiers, personal names, host paths, URLs and mirrors. The smoke example contains no workload generator or quality hints. Round 1 B and C reports are historical. This author check extends the preceding verifier and requires fresh Role B review.
""")
(base/'A-REPORT.md').write_text('\n'.join(lines))
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
