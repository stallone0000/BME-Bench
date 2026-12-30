# Role A engineering report

## Decision and scope

The task exercises the fMRI-only synthesis branch with missing diffusion imaging. The paper and pinned repository are mapped in PROVENANCE.md. The large training configuration would exceed the budget. We reuse its offline sparse inference kernels with small instrument-calibrated features and the original 200 encoding positions, 160 parcels and six systems. The problem evaluates recovery from simulated measurements. No diagnostic or patient performance is inferred. The seed GPU hint is superseded by the measured CPU result.

## Execution path

The immutable acquisition module uses the official time and check banks, each executing learned-layer operations with deterministic calibration parameters. A position tag selects an echo slope expert. The polarity branch cancels the navigator. The network router then applies a regional gain correction. Signed pairs through GELU realize the calibrated channels. Both forward method ASTs were compared with Network/FC_SC_gen/models/Connect_gen.py and Connect_gen_f.py and matched exactly. Only bank sizes/defaults, imports and comments were adapted in the extracted kernels. In every evaluation the calibrated result must reproduce the pre-echo mixed measurement to absolute 1e-10. Removing the calibrated branches changes that result. The parent checks the two fixed module hashes. It keeps targets and scoring separate from the numerical subprocess, which receives only measured arrays and calibration information. The prescribed modules and method calls are the only path to a score. This process separation assumes compliant task code and is not intended as OS isolation against a hostile root user.

The starter preserves the incompatible spatial outer product, hard atlas pooling and additive two-branch refinement interface with the unavailable encoders replaced by identity maps. A solution must adapt both modules. The verifier independently recomputes temporal Pearson matrices and enforces symmetry, PSD, unit diagonal, range, finite shapes, dtype and signal bounds on all 24 scans.

The phantom uses overlapping hemodynamic responses with undershoots and signed covariance patterns. Each activation interval has a hidden recruitment state. These can change inside a reporting window. Partial volume contamination varies with motion and follows source-specific sub-TR interpolation. There are drift and physiology channels, spin history, thermal noise, sparse transients, regional gaps and volume censoring. Two scans per regime have new anatomy and recruitment. Each also has 24 independent amplitude realizations for a matched repeat target. Distinct subject and repeat targets penalize both loss of individual differences and overfitting the particular scan. Pooling uses RMS at both levels, so no regime can offset a failed row.

## Reference and control design

The reference solves for regional response amplitudes and nuisance loadings jointly. Its matrix-free forward and adjoint pair uses a time-dependent sparse mixing operator. Block-preconditioned conjugate gradients and residual reweighting separate outliers from real responses. An initial population fit supports within-interval Gaussian likelihood routing. A second fit conditions the missing responses on the selected spatial covariances. The generator corrects individual covariance for missing power with local posterior variance estimates and separately propagates centered profile power into the matched cohort covariance. The independent inner-product check on the first scan of each regime gave a maximum relative discrepancy of 7.66360370145689e-14.

The static control uses uncoupled weighted ridge, a network mean fallback for completely absent parcels, bounded amplitudes and static covariance shrinkage. The strong control shares the full sparse inverse, nuisance model, robust fitting, preconditioner and uncertainty correction. It estimates a continuously varying library mixture by nonnegative least squares on each reporting window with shrinkage. Its longer averaging support stabilizes sample covariance but loses rapid state changes. Both controls pass smoke and hard geometry checks. The bypass computes a separate least-squares reconstruction and saves an independent output while leaving the required code unchanged. It and the untouched starter fail at the old atlas method. No frontier agent trial was run.

## Reproduction and resources

Build the environment with Docker using tag `bmebench-a-bme-117-npjdigitalme-braincsd-a-hierarchic:dev`. Run `check.sh` in this directory. The logs in results/ contain the full scores, checks, elapsed milliseconds, reward and cgroup memory peak. Runs use fresh ARM64 containers with --rm, --network none, two CPUs, a 3 GiB hard memory and swap total, and no GPU. The Docker image ID is recorded in build.log. Timings include verifier startup and grading and exclude smoke. The oracle score arrays were exactly equal in two consecutive runs. The slower run took 12.587 s, allowing 47.7× at the 600 s Harbor timeout and 45.3× at the internal limit.

| Run | Reward | Seconds | Peak MiB | Hard checks | Pooled axes failed | Regimes failing ≥2 |
| --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 1.597 | 719.58 | atlas interface | n/a | n/a |
| standalone_bypass | 0.0 | 1.669 | 721.05 | atlas interface | n/a | n/a |
| decoupled_or_static | 0.0 | 6.515 | 776.75 | pass | 6 | 12 |
| strong_competent_baseline | 0.0 | 12.624 | 855.63 | pass | 6 | 12 |
| oracle1 | 1.0 | 12.436 | 844.56 | pass | 0 | 0 |
| oracle2 | 1.0 | 12.587 | 842.78 | pass | 0 | 0 |

## Binding limits

Headroom is 100 × (limit − error) / limit. Limits were rounded to four decimals after multiplying pilot values by 1.22. Geometric and schema checks are exact pass/fail gates with the public numerical tolerances. The oracle passed all 24 scans and all 78 inequalities on both runs. The resource limits are guardrails, separate from the competitive metrics.

| Pooled axis | Oracle | Limit | Headroom | Static | Strong | Strong result |
| --- | --- | --- | --- | --- | --- | --- |
| Retained | 0.13678498 | 0.1669 | 18.04% | 0.55655896 | 0.18021825 | fail |
| Censored | 0.23348792 | 0.2849 | 18.05% | 0.90177736 | 0.33484325 | fail |
| Run | 0.03480755 | 0.0425 | 18.10% | 0.16236571 | 0.04711935 | fail |
| Windows | 0.08040779 | 0.0981 | 18.03% | 0.34311725 | 0.10715237 | fail |
| Change | 0.02291602 | 0.028 | 18.16% | 0.12503271 | 0.02815005 | fail |
| Cohort | 0.06524954 | 0.0796 | 18.03% | 0.11644900 | 0.08587344 | fail |

### All regime headrooms in percent

| Condition | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 rapid-motion | 18.02 | 18.04 | 18.13 | 18.02 | 18.08 | 18.04 |
| R02 long-voids | 18.04 | 18.04 | 17.96 | 18.04 | 18.07 | 17.99 |
| R03 thermal | 18.02 | 18.04 | 18.01 | 18.04 | 17.97 | 18.05 |
| R04 drifting-field | 18.04 | 18.03 | 18.10 | 18.07 | 18.13 | 17.98 |
| R05 through-plane | 18.05 | 18.04 | 17.98 | 18.03 | 17.93 | 18.08 |
| R06 respiratory | 18.06 | 18.03 | 18.10 | 18.01 | 17.88 | 18.02 |
| R07 burst-loss | 18.05 | 18.04 | 18.01 | 18.04 | 17.95 | 18.04 |
| R08 weak-coupling | 18.02 | 18.02 | 18.03 | 18.05 | 18.09 | 18.01 |
| R09 spikes | 18.01 | 18.03 | 18.03 | 18.04 | 17.95 | 18.08 |
| R10 focal-shadow | 18.01 | 18.03 | 18.01 | 18.04 | 18.06 | 18.04 |
| R11 spin-history | 18.02 | 18.03 | 18.05 | 18.03 | 18.01 | 18.05 |
| R12 joint-stress | 18.04 | 18.02 | 18.11 | 18.02 | 17.96 | 17.99 |
| Pooled | 18.04 | 18.05 | 18.10 | 18.03 | 18.16 | 18.03 |

### Strong control by condition

| Condition | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 rapid-motion | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R02 long-voids | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| R03 thermal | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R04 drifting-field | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R05 through-plane | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R06 respiratory | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| R07 burst-loss | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R08 weak-coupling | pass | FAIL | FAIL | FAIL | pass | FAIL |
| R09 spikes | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| R10 focal-shadow | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| R11 spin-history | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| R12 joint-stress | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| Pooled | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

### Reference errors

| Condition | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 rapid-motion | 0.14158697 | 0.21202718 | 0.03250234 | 0.07517171 | 0.02228233 | 0.06237231 |
| R02 long-voids | 0.12220014 | 0.23308073 | 0.03683728 | 0.08884745 | 0.02384092 | 0.06724599 |
| R03 thermal | 0.15650624 | 0.26103753 | 0.03919258 | 0.09114503 | 0.02428150 | 0.06424577 |
| R04 drifting-field | 0.13014503 | 0.23665023 | 0.03341498 | 0.07496780 | 0.02128495 | 0.06528417 |
| R05 through-plane | 0.14185038 | 0.22785110 | 0.03370956 | 0.07778911 | 0.02084454 | 0.06578002 |
| R06 respiratory | 0.12250079 | 0.20876517 | 0.02989242 | 0.06961086 | 0.01938146 | 0.06525975 |
| R07 burst-loss | 0.13226273 | 0.21800524 | 0.03369915 | 0.07925750 | 0.02551652 | 0.06573162 |
| R08 weak-coupling | 0.12804916 | 0.27748639 | 0.03590135 | 0.08269112 | 0.01900288 | 0.06624426 |
| R09 spikes | 0.11913672 | 0.21843950 | 0.03000067 | 0.06851743 | 0.01854427 | 0.06561612 |
| R10 focal-shadow | 0.11971171 | 0.21074629 | 0.03181041 | 0.07212417 | 0.02695771 | 0.06474729 |
| R11 spin-history | 0.14739882 | 0.23459684 | 0.03556770 | 0.08115059 | 0.02549985 | 0.06580324 |
| R12 joint-stress | 0.16982650 | 0.25215814 | 0.04291088 | 0.09805291 | 0.02551486 | 0.06454156 |
| Pooled | 0.13678498 | 0.23348792 | 0.03480755 | 0.08040779 | 0.02291602 | 0.06524954 |
