# Round 1 engineering report

The archived winner runs unmodified through the same three extension methods. It scored 1.0 on the archived task and 0.0 on the frozen sequential task. It completed 50 scored triggers, passed all ten surveys and failed all forty later triggers. All six private controls scored 0.0. The reference passed 64/64 on each of four Docker runs. The smallest and largest margins across the five pooled readouts and all 25 regime ceilings on both seeds were 17.75% and 20.08%.

## Mechanism and grounding

The installed instrument retains the 200 Hz temporal and spectral paths, depthwise positional convolution, split spatial and temporal attention and masked voltage projection. See PROVENANCE.md for the paper and repository mapping. The read-only upstream checkout is at b9e961003214326972c567eff390e75b0287e32a. A seeded two-layer forward, masked readout input gradient and parameter state matched exactly in Docker. The MIT notice matches the upstream license. The synthetic electrical replay rig, current dipole model and scoring are benchmark extensions. Model weights are fixed at initialization. The limits describe phantom engineering quality and have no patient safety interpretation.

Five regimes each have two sessions and five triggers. The 768 parallel slots replay the same signed source drives at known site-specific gains. The survey is followed by narrower readouts, changing masks and pilots, unknown spatial contact changes, correlated line noise, and new corrupt lines. The contact perturbation acts on the full differential voltage before masking, with common-average referencing. Ocular and muscle drives load a decaying state whose contribution to later fields passes through the changing contacts. Each trigger is generated only after the previous return is cloned and scored. No future frame enters the prefix score. The verifier and submission share a Python process, so the interface and integrity checks assume compliance with the explicit prohibition on inspecting the harness.

The reference differentiates the supplied layers. It identifies survey support and directions from nuisance-projected subspaces with site replacements. Each subsequent fit uses a contact-dependent design, screens residuals for corrupted lines, and includes the full relaxation history. It uses healthy-row covariance and eliminates linear trial amplitudes while updating common source directions and each trigger's contact modes. Only the current estimates are returned. The reference reads no hidden labels, seeds, private modules or regime identifiers.

## Scoring audit

The verifier independently differentiates single covectors and applies contact changes directly in voltage space. It evaluates the local prefix Jacobian on the true healthy sets. It compresses the slot axis onto the span of all replay and nuisance drives for the nonlinear terms and includes orthogonal-complement variation of the linear amplitudes. An independent finite-difference check formed the full Jacobian and pseudoinverse on four successively longer prefixes with non-diagonal covariance, state carryover, missing rows and contact modes. The largest relative current covariance discrepancy was 3.73e−11. See r1/audit.py and r1/audit-locked.log.

The arithmetic mean limit is 1.22 and every regime maximum is limited to 1.255. Margins are 100 × (1 − observed / limit). Each table entry shows the observed ratio and its margin. The five metrics are the continuous reconstruction objectives. The calibration and repeat tolerances, rank, support, voltage, coefficient, fault and resource checks are separate pass/fail requirements.

| Readout | Dev mean | Dev maximum | Fresh mean | Fresh maximum |
|---|---:|---:|---:|---:|
| missing voltage | 1.000067 (18.03%) | 1.020437 (18.69%) | 0.999293 (18.09%) | 1.023895 (18.41%) |
| fast changes | 1.001153 (17.94%) | 1.032265 (17.75%) | 0.999006 (18.11%) | 1.031623 (17.80%) |
| source components | 0.998656 (18.14%) | 1.018777 (18.82%) | 0.997120 (18.27%) | 1.009775 (19.54%) |
| nuisance separation | 0.999937 (18.04%) | 1.031482 (17.81%) | 0.999535 (18.07%) | 1.023618 (18.44%) |
| clean neural telemetry | 0.999822 (18.05%) | 1.017693 (18.91%) | 0.997825 (18.21%) | 1.015607 (19.08%) |

| Seed and regime | Missing voltage | Fast changes | Components | Nuisance | Neural lines |
|---|---:|---:|---:|---:|---:|
| Dev synchronous | 1.017848 (18.90%) | 1.015613 (19.07%) | 1.018777 (18.82%) | 1.013729 (19.22%) | 1.012757 (19.30%) |
| Dev contact_dropout | 1.010499 (19.48%) | 1.032265 (17.75%) | 1.013828 (19.22%) | 1.011022 (19.44%) | 1.012053 (19.36%) |
| Dev ocular_memory | 1.016467 (19.01%) | 1.020613 (18.68%) | 1.011935 (19.37%) | 1.018242 (18.87%) | 1.006615 (19.79%) |
| Dev crowded_fast | 1.013669 (19.23%) | 1.015609 (19.08%) | 1.008565 (19.64%) | 1.031482 (17.81%) | 1.006673 (19.79%) |
| Dev line_interference | 1.020437 (18.69%) | 1.023327 (18.46%) | 1.014624 (19.15%) | 1.023898 (18.41%) | 1.017693 (18.91%) |
| Fresh synchronous | 1.023895 (18.41%) | 1.031623 (17.80%) | 1.008281 (19.66%) | 1.013896 (19.21%) | 1.011188 (19.43%) |
| Fresh contact_dropout | 1.012197 (19.35%) | 1.007804 (19.70%) | 1.009775 (19.54%) | 1.023618 (18.44%) | 1.015607 (19.08%) |
| Fresh ocular_memory | 1.006152 (19.83%) | 1.009729 (19.54%) | 1.005119 (19.91%) | 1.013045 (19.28%) | 1.007974 (19.68%) |
| Fresh crowded_fast | 1.010877 (19.45%) | 1.023521 (18.44%) | 1.002956 (20.08%) | 1.005743 (19.86%) | 1.008660 (19.63%) |
| Fresh line_interference | 1.005473 (19.88%) | 1.009154 (19.59%) | 1.005854 (19.85%) | 1.019394 (18.77%) | 1.008033 (19.68%) |

## Execution and discrimination

Development root 307921 and fresh validation root 280898476427646 each derive ten separate sessions. After freezing the complete task, r1/validate.sh drew the validation root from OS entropy. The only fresh-suite edit was the root constant. No acceptance thresholds or task files changed between those runs. The independent repetitions have identical per-frame results within each seed, and the verifier's full-session repeats had zero relative difference. Peak RSS was 1098.72 MiB. The slowest reference took 60.636 s, giving 9.40× headroom against the 570 s internal guard and 9.90× against the external limit.

| Run | Reward | Checks passed | Frames passed | Hard passes | Regimes failed | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev-1 | 1.0 | 64/64 | 50/50 | 50/50 | 0 | 60.326 | 1098.72 |
| dev-2 | 1.0 | 64/64 | 50/50 | 50/50 | 0 | 60.636 | 1072.22 |
| fresh-1 | 1.0 | 64/64 | 50/50 | 50/50 | 0 | 55.777 | 1054.74 |
| fresh-2 | 1.0 | 64/64 | 50/50 | 50/50 | 0 | 59.061 | 1078.25 |
| r0_winner | 0.0 | 18/64 | 10/50 | 10/50 | 5 | 222.186 | 1002.80 |
| strong_competent_baseline | 0.0 | 25/64 | 17/50 | 50/50 | 5 | 62.961 | 1120.60 |
| short_memory | 0.0 | 38/64 | 30/50 | 30/50 | 5 | 42.158 | 1071.71 |
| decoupled_or_static | 0.0 | 18/64 | 10/50 | 10/50 | 5 | 58.897 | 1066.57 |
| standalone_bypass | 0.0 | 5/24 | 0/0 | 0/0 | 5 | 5.958 | 906.14 |
| nop | 0.0 | 5/24 | 0/0 | 0/0 | 5 | 7.581 | 909.98 |

A 0/0 frame count means the required interface was absent at the first call of every session. These controls received explicit interface failures. They did not time out.

* **r0_winner** comes from the recorded source creation in step 11 and patches 10, 15, 27, 29 and 43. r1/replay.py applies these edits to the archived starter. r1/winner.log records the trajectory and source digests. The replay matched the original trial's entire 21-check JSON excluding only time and memory. The same submission passed the new calibration tests, including direct independent probes. Maximum frame transfer error was 1.59e−6 against the 3e−5 tolerance. The smallest post-survey source error ratio was 335.38 against the 1.255 ceiling. Its independent per-frame estimates cannot account for changing loading or relaxation.
* **strong_competent_baseline** uses the complete joint tracker, exact calibration and all time points. It weights by each line's marginal variance. All 50 hard checks passed. Ignoring the off-diagonal covariance violated the ceilings in all five regimes and the pooled nuisance and neural line limits. During design a milder interference model let this baseline pass four regimes. The final acquisition model increased covariance condition numbers to 120 and 240 with fixed average variance and unchanged score thresholds.
* **short_memory** uses full correlated noise and the same joint fit with a two-trigger finite impulse approximation to the relaxation. Across ten sessions it passed all 30 frames through trigger two, then failed all 20 frames where older polarization contributions first matter.
* **decoupled_or_static** is the archived reference solver with exact calibration, support replacements, fault rejection and direction refinement on each isolated trigger.
* **standalone_bypass** is a functioning direct end-to-end sensitivity and replay decoder. Its direct path passed the numerical and hard requirements on a separately exercised five-trigger session in the audit. It supplies no integration methods, so the required verifier calls fail.
* **nop** leaves the starter untouched.

## Reproduction and handoff

r1/frozen.sha256 covers the full task. PUBLIC-HANDOFF.md covers the complete public surface. The public context contains one schema-only call, no verifier or oracle, and no paper, mirror or machine identifiers. Previous B and C reports refer to the archived round. The current task includes a working private verifier for independent review.

Use the image tag bmebench-a-bme-201-iclr-cbramod-a-criss-cross-brain-f:r1 with the environment directory as build context. The authoring run.sh takes a mode and log label. For the archival positive check use r0_winner archive. For the winner and the diagonal-noise baseline use the corresponding control name as both arguments. Use oracle dev-1 for the first reference run. Then run bash r1/validate.sh for the remaining evidence. It reuses the recorded fresh seed when present. The wrapper sets the four thread limits, two CPU cores, no network, 3 GiB memory, automatic removal and an exit cleanup trap. All logs are under r1 and each control has its own verifier.log. Run python3 -B r1/check.py to recheck evidence and compare with the original archived trial. Remove the scoped image after testing.
