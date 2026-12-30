# Round 2 hardening and verification

**Ready for independent Role B verification.** This is one offline CPU planning task in T10_TDST. Earlier B and C reports refer to Round 1. The archived tasks are unchanged. The current suite extends the previous independent verifier and is supplied as Role A evidence.

## Physical changes

The stationary nozzle, couch reservations, material-frame wedge transport, measured depth table, exposure quadrature and hard dose-volume report are retained. The extraction audit rebuilt all five engine and calibration files byte for byte from the pinned checkout. PROVENANCE.md distinguishes the upstream components from synthetic phantom assumptions.

The controller programs integer packets from a finite store. Each pass can inject a different amount after feedback. A shared parent must leave room for every child injection, have enough charge at extraction and permit exact emptying on every leaf. Siblings can overlap in wall time. They cannot trade inventory. Residual heat at the selected pulse end attenuates the transmitted fluence before the new incident load is deposited. A change to one command therefore changes the normalization of later dose columns on every descendant path. A zero command leaves the inventory unchanged after injection. The calibrated unit columns remain auditable for every scenario, including absent branches.

The source model and thermal transmission law are engineering assumptions for a phantom. They have no device validation or clinical use. Both the physical recurrence and the pass balance rules appear in the public contract. The public smoke case has a single reservation.

The private generator varies the fixed wedge and baseline drift, breathing asymmetry and latency, tight cooling intervals, distal heterogeneity, late breathing amplitude and compound disturbances. Each regime has two variants. Filter sensitivities vary with pass, slot and range, refills depend on observation, and trace order is shuffled with incidence. The development and validation suites share the generator and all thresholds. The frozen manifests differ only in the reference optimizer across the four validation rounds. The four controls independent of that optimizer used the same public files, image and verifier throughout. The standalone bypass was rerun with the final optimizer. All five controls ran against the same frozen verifier.

## Replay of the actual winner

The source log digest, ten verbatim edit commands and three materialized engine files are in a-controls/r1_winner. The installation skips intermediate diagnostics, preserving all file writes including one preceding a failed intermediate smoke test. The archived verifier scored 26/26. All 120 reported endpoints matched the original run exactly. The hashes of all three installed engine files match across versions. See results/r2/verify-replay.log.

The previous solver relaxed all alternatives, progressively fixed leading columns, then used quantized coordinate sweeps, pair updates and randomized restarts. It accounted for path incidence and additive heat. It used incident weights as delivered fluence and had no inventory balance. Its timing and transport remain executable. All twelve submitted schedules violate the charge rules and fail dose ceilings even when those violations are ignored. The 72 paths end with 4 to 22 unspent packets. Target RMS spans 1.580 to 2.013 Gy against a 0.494 Gy ceiling. V95 is zero on at least one path in each case.

## Methods and controls

The reference starts with coupled dose forms, nonnegative active sets and column exchanges. It differentiates heat-dependent transmission through every affected row, refits bounded weights, projects cumulative packet balances down the observation tree, then searches integer rounding errors through a triangular approximation. Same-node transfers and gate changes are rescored with full downstream attenuation. Tight dose or heat reserves trigger additional fits. The algorithm reads only case inputs and unit columns.

The upgraded six-start baseline uses the same nonlinear derivative and cumulative charge constraints. It balances integer quotas by least rounding error and repairs gate and range choices with exact nonlinear ranking after each sweep. It passes all integration, calibration, transport, charge and safety checks. Its remaining failures are motion dispersion. The decoupled control fits one third of the prescription independently at each observation. The standalone Gaussian gives identical policy hashes on all twelve unmodified cases and fails only the calibrated instance-kernel intervention. The untouched workspace is the no-op control.

## Docker results

All runs used the requested Round 2 image on linux/arm64, two CPUs, four GiB, no network, no GPU and automatic removal. The launch environment pins all four requested thread variables to two. The verifier uses the documented single-thread BLAS setting in its workers. Each run has a log and JSON under results/r2. Run bash build.sh followed by bash validation.sh MODE from this directory to reproduce.

| Mode | Reward | Checks | Accepted cases | Failed regimes | Seconds | Peak worker MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 26/26 | 12/12 | 0 | 76.41 | 953.1 |
| dev2 | 1.0 | 26/26 | 12/12 | 0 | 80.61 | 953.2 |
| fresh1 | 1.0 | 26/26 | 12/12 | 0 | 81.57 | 953.1 |
| fresh2 | 1.0 | 26/26 | 12/12 | 0 | 89.04 | 953.0 |
| regression | 1.0 | 26/26 | 12/12 | 0 | 89.36 | 953.1 |
| regression2 | 1.0 | 26/26 | 12/12 | 0 | 85.22 | 953.1 |
| regression3 | 1.0 | 26/26 | 12/12 | 0 | 79.20 | 953.1 |
| r1_winner | 0.0 | 11/26 | 0/12 | 6 | 243.71 | 528.8 |
| strong_competent_baseline | 0.0 | 21/26 | 8/12 | 4 | 68.04 | 953.1 |
| decoupled_or_static | 0.0 | 9/26 | 0/12 | 6 | 44.34 | 195.7 |
| standalone_bypass | 0.0 | 25/26 | 12/12 | 0 | 75.59 | 953.2 |
| nop | 0.0 | 1/22 | 0/12 | 6 | 6.74 | — |

The strong baseline misses 4 cases across 4 regimes. Its failing cases are r1_a, r2_b, r3_b, r6_a. The no-op control produced no valid plans, so the verifier recorded a completeness failure in place of five score comparisons.

## Binding limits

Each cell gives pooled mean / maximum over the six regime maxima. Each regime separately enforces the same case ceiling. Headroom is 100 × (1 − value / ceiling).

| Metric | Limits | Development | Reserve % | Fresh | Reserve % | Strong baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| target | 0.47500 / 0.49400 | 0.38260 / 0.40919 | 19.45 / 17.17 | 0.38726 / 0.40950 | 18.47 / 17.11 | 0.41964 / 0.46275 |
| motion | 0.08300 / 0.08700 | 0.06876 / 0.07223 | 17.16 / 16.98 | 0.06875 / 0.07243 | 17.17 / 16.75 | 0.08525 / 0.09107 |
| distal | 4.82000 / 5.02000 | 3.90446 / 4.10520 | 18.99 / 18.22 | 3.92606 / 4.17940 | 18.55 / 16.75 | 3.84029 / 4.23475 |
| interim | 0.38700 / 0.40200 | 0.31481 / 0.33892 | 18.65 / 15.69 | 0.31372 / 0.33503 | 18.94 / 16.66 | 0.35487 / 0.37988 |
| heat | 3.84000 / 3.97000 | 3.13413 / 3.34773 | 18.38 / 15.67 | 3.12572 / 3.33039 | 18.60 / 16.11 | 3.32727 / 3.63283 |

Worst safety endpoints are taken over every path and case. For lower bounds the reserve is 100 × (value / floor − 1).

| Endpoint | Limit | Development | Reserve % | Fresh | Reserve % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target peak | ≤13.3 | 10.90363 | 18.02 | 10.97550 | 17.48 |
| Entrance peak | ≤9.2 | 7.59091 | 17.49 | 7.46978 | 18.81 |
| Distal peak | ≤9.85 | 7.96139 | 19.17 | 8.09952 | 17.77 |
| D95 | ≥7.65 | 9.14662 | 19.56 | 9.13131 | 19.36 |
| V95 | ≥65 | 79.16667 | 21.79 | 78.33333 | 20.51 |

The ten binding continuous checks (five pooled and five maxima) range from 15.67% to 19.45% headroom across both suites. Individual case diagnostics span 15.67% to 27.31%. Worst safety reserves span 17.48% to 21.79%. The verifier has 6.74× time reserve and the slowest planning worker has 5.27×. Maximum RSS was 953.16 MiB.

## Reproducibility and disclosure

The first validation offset was 80345245. Both preliminary runs passed, but one distal RMS reserve was only 13.71%. The preliminary records remain in results/r2/preliminary. I added active-set retries for narrow reserves without changing thresholds or the generator. A second validation at offset 85482636 passed all checks and met the pooled and worst-case targets. An individual interim value had 28.55% slack. I added a balanced refit that accepts only an improvement to the largest normalized burden while retaining safety reserves. A third holdout at offset 26571122 passed with 14.45% target reserve and one interim value with 30.04% slack. I then expanded the exact thermal replay of alternate gates and paired changes and included the dose-volume endpoints in the balance check. All three earlier offsets are rerun as regression sets. All three regression suites pass and their pooled and worst-case reserves range from 15.79% to 19.91%. One nonbinding case in regression2 still has 28.55% interim headroom. Its paired case sets that regime’s interim maximum. The earlier results are retained in results/r2/second and results/r2/third. The final manifest was written before drawing the fresh seed offset 19571180. All twelve policy hashes differ between suites. Every policy hash, case endpoint, error and aggregate repeats exactly within its suite.

The worker uses a lower triangular history matrix. The separate verifier advances scalar charge, heat and dose on each path. The analytic audit includes shared ancestry, simultaneous siblings, nonterminal peaks, zero pulses, temporary deficits, overflow before extraction and nonzero final inventory. The worker and scalar implementation also agree to 1e-12 Gy on 120 random policies. See upstream.log, check-contract.log and frozen.sha256. PUBLIC-HANDOFF.md contains only participant-visible information and public digests. The original MIT notice remains in tests/LICENSE.
