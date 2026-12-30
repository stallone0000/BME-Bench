# Role B independent verification

**Needs Role A repair.** The native oracle failed the individual stripe limit on acquisition 11. An independent offline repeat reproduced all twelve stripe errors exactly. On that acquisition the strong TV control achieved 0.06590783336 against 0.109. The reference solution achieved 0.16555543379. A 15% margin requires at most 0.09265. Review convergence of the shared offset estimate at larger image sizes. The oracle's projection RMSE of 0.01420669 on this scan shows that good projection agreement alone can conceal substantial calibration error.

## Independence and scope

I inspected the public files first and matched their hashes to PUBLIC-HANDOFF.md. I found no identifying metadata or source links. The authorized imaging base has an empty default user and the Dockerfile keeps root. The CPU contract and zero GPU allocation agree. The task couples actual fan-beam line integrals, detector calibration and a pretrained transformer with the supplied flow path. No malformed acquisition is required by the public contract. The adapter rejects malformed responses.

I moved the existing tests unopened to preblind-tests and wrote the new tests from the public specification. The blind-freeze.sha256 manifest predates solution inspection. I rechecked the hashes after Harbor. No acquisition, threshold or seed was adjusted after freezing.

The grader verifies six fixed file digests, copies only the two candidate modules alongside clean dependencies, runs the public worker as UID 65534, and independently applies Sampler.advance after each stage. The verifier uses fresh arrays over pipes and ignores saved workspace results. It checks all stage bounds, exact missing-view locks, full-domain Gaussian probes, and the final post-prior image. Independent inner-product checks of the reference pair across all acquisitions gave a maximum absolute discrepancy of 1.99e-12. The largest oracle probe error was zero.

The 3 GiB check samples combined worker and grader RSS every 50 ms. The native oracle peaked at 1,060,458,496 sampled bytes. This estimate can miss brief peaks or additional child processes and can count shared pages twice. The shell initializes failure logs before launching the timed grader. The verifier uses no network. Harbor ran with the supplied task configuration, which omits an explicit allow_internet setting. The separate controls and repeat used Docker network isolation.

## Hidden workload

Two seeded acquisitions per family give 36 checks per family. Each scan has four sets of bounds, forward and adjoint checks, then six individual metrics. Six pooled checks and two integration checks bring a complete run to 224. Crashes report only checks reached plus the execution failure.

| Scan IDs | Regime | Stress |
|---|---|---|
| 0–1 | sparse | 28 and 31 uneven staggered views |
| 2–3 | excursions | Seven large shared offset excursions |
| 4–5 | dropout | Locked views and clustered missing bins |
| 6–7 | motion | Higher drift variance and changing magnification |
| 8–9 | impulses | Elevated noise and 1.5% impulse probability |
| 10–11 | focal | Moving inclusions and new focal contrast |

Acquisition 11 has N=64, V=40, B=109, radius 140.8, pitch 0.70 and spread 0.21. Every channel has at least 72 valid observations across both sections. The peak absolute true offset is 0.836332 or less, and the largest absolute drift is below 0.338. The generated targets and locks passed range and equality checks.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verify seconds | Pass | Fail |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 0 | 23.093256 | 223 | 1 |
| nop | 0.0 | 0 | 2.724021 | 2 | 2 |

The 600 s verifier allowance is 25.98 times the oracle duration. Harbor logs are under synth/b-verify-jobs in the task's oracle and nop jobs. The nop forward error was 10.97286 and the adapter rejected the flattened transpose. See b-controls/native.sh for reproduction.

## Discrimination

The standalone control ignores the geometry and returns constant support and zero probes. Static solves a bounded robust TV problem with encoder drift and zero offsets. The strong solver uses the known blur and adjoint, heteroscedastic pseudo-Huber loss, spatial and through-plane TV, joint bounded L-BFGS-B updates for material, drift and offsets, and prior feedback. Its maximum operator error was below 8e-15. The additional solver run changes only the stage iteration limits from 300/400/500/600 to 700/800/900/1100. Reproduce with bash b-controls/run.sh standalone-bypass static strong-competent-baseline converged.

| Control | Pass | Fail | Reward | Families with failures |
|---|---:|---:|---:|---|
| nop | 2 | 2 | 0.0 | integration, sparse |
| standalone-bypass | 50 | 174 | 0.0 | dropout, excursions, focal, impulses, motion, pooled, sparse |
| static | 159 | 65 | 0.0 | dropout, excursions, focal, impulses, motion, pooled, sparse |
| strong-competent-baseline | 223 | 1 | 0.0 | sparse |
| converged | 223 | 1 | 0.0 | sparse |

The original strong control missed only scan 0 stripe RMSE at 0.17326611156 against 0.109. The oracle obtained 0.02086514643 there. This fails the two-regime discrimination requirement. Neither solution was used to choose the scans.

## Quantitative margins

Headroom is 100 × (limit − oracle) / limit. Individual rows show the maximum over 12 acquisitions for each solver. The last column gives the extended iteration run.

| Metric | Scope | Limit | Oracle | Headroom | Strong TV | Extended TV |
|---|---|---:|---:|---:|---:|---:|
| attenuation | pooled | 0.0121 | 0.0042908767 | 64.54% | 0.0057514427 | 0.0056643970 |
| attenuation | individual | 0.0149 | 0.0062995519 | 57.72% | 0.0099038926 | 0.0089181950 |
| edge | pooled | 0.0131 | 0.0040014530 | 69.45% | 0.0055123705 | 0.0055057510 |
| edge | individual | 0.0178 | 0.0042516698 | 76.11% | 0.0067551000 | 0.0067466670 |
| change | pooled | 0.014 | 0.0018222261 | 86.98% | 0.0020239117 | 0.0020234386 |
| change | individual | 0.0172 | 0.0023238933 | 86.49% | 0.0025973481 | 0.0025964404 |
| drift | pooled | 0.005 | 0.0015348642 | 69.30% | 0.0023066457 | 0.0022497421 |
| drift | individual | 0.00755 | 0.0028344125 | 62.46% | 0.0042219224 | 0.0041859052 |
| stripe | pooled | 0.0908 | 0.0601677164 | 33.74% | 0.0555181556 | 0.0571738049 |
| stripe | individual | 0.109 | 0.1655554338 | -51.89% | 0.1732661116 | 0.1228856839 |
| projection | pooled | 0.0389 | 0.0132987620 | 65.81% | 0.0151885095 | 0.0151847952 |
| projection | individual | 0.0478 | 0.0144061318 | 69.86% | 0.0177656003 | 0.0177503982 |

The extended solver reduced its worst stripe error to 0.1228856839 and still failed just one family. Role A should improve reference calibration and review discrimination on a fresh independent workload before another gate. Raising the individual stripe ceiling enough for the current oracle to have 15% headroom would also admit both TV runs.
