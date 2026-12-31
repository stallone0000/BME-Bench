# Role A engineering report for Round 1

## Scope

The task remains a single extension to the registered head-and-neck contour pipeline. The planning geometry, bilateral target cloud, mask sectors, mandible-based trim and actual-fraction slope code are unchanged. The local upstream HEAD is `0a713611d45b26b6a870a9d952e42c3a951edaa7`. PROVENANCE.md maps the paper and code. The synthetic acquisition model is an engineering stress test. It supports no clinical decision or dose claim.

The verifier has sole custody of the observation series. At each fraction it transmits one scan, planning information, paired landmarks and the previously committed radii. The next packet is created only after receiving and validating the answer. The submission cannot revise a prior contour. The downstream analysis measures the same committed surface for every endpoint. The isolated process receives the checked starter plus the submission suffix. The same worker handles interleaved interface tests, including an exact replay after three other courses. The verifier samples worker high-water RSS and checks upstream function signatures. Isolation and replay do not constitute a general sandbox or proof of statelessness.

## Structural changes and trade-offs

* Each translated, rotated polygon has a pose that varies across planes. Correlated bony mismatches compete with true axial twist and bend. The observation geometry, setup and registered anatomy are distinct.
* Acquisition rings follow an independent eccentric axis that tilts with slice position, jitters and resets during the series. Evolving tissue, yielding shell contact, uncertain polymer contrast, partial volume, streaks and missing wedges create overlapping intensity explanations.
* Six regimes emphasize contact, axis displacement, deep focal regression, flexion, scatter and mixed stress. Each has 16 courses per endpoint at fractions 5, 10 and 15. There are 288 scored courses, 1,440 scored scans and 25 additional interface calls. The surface error includes its worst 5% tail. Target error includes clearance, its worst 5% tail and a one-sided missed-protrusion tail. These replace the earlier isolated maxima as gates. The maxima remain diagnostics. The other axes measure angular detail, mask-sector extrema, per-plane area and the trend at every acquired endpoint from fraction 5.
* Spatial smoothing reduces noise yet can flatten a retreating target front. A conservative inward displacement can reduce missed protrusion while inflating mask separation and area loss. Borrowing earlier contours across missing sectors can stabilize the current estimate or carry a transient swelling into later trend estimates.

## Reference and verification

The reference estimates axis position and tilt from spectral coherence, fits radial harmonics with axial regularity and refines the axis using the phase residual. It compares separated and contact profile fits, estimates pose from robustly matched landmarks and distributes planning-relative changes onto polygon vertices. A curvature penalty and local residual correction use the preceding committed surface. It sees only the public packet. No generator, regime, seed or hidden truth enters the solution.

The full public helper prefix is 3,951 bytes. Its digest and the rest of the public surface are in PUBLIC-HANDOFF.md. The developer smoke contains one synthetic cylinder. The private audit rechecks signed distances, contact, sector maxima, polygon area, trends and invalid returns. It compares all six losses against the public measurement pipeline and independent sorted tails, verifies zero loss at exact truth, and checks the contents and ordering of streamed packets. See r1/audit.log and r1/task-config.log. Role A used manual ARM64 Docker verification with the physics-robotics base image. No new end-to-end solver trial or native Harbor trial was performed.

## Calibration protocol

The preliminary 144-course suite showed that a protrusion-only tail varied substantially with the number of exposed targets. The final target metric also measures large bilateral clearance errors on covered vertices. A first holdout passed but had about 12% margin on area and worst-regime trend. It became calibration data. The larger suite uses both initial banks (12837000 and 2567233401) for development. This doubles the number of courses in each regime and reduces the influence of any one anatomy. The oracle and all six formulas remained fixed during this expansion. The verifier time budget scales to 1,080 seconds for the expanded suite, with a 1,090 second watchdog, 1,140 second container timeout and the original 3,600 second agent timeout.

The expanded pilot used two more banks (1341534368 and 3872616270). It passed at 1.0 with pooled margins from 17.06% to 20.37%. The contact regime left 10.22% against the initial trend cap of 0.206. A superseded in-progress winner trial was stopped and excluded. The next calibration used a 0.218 trend cap and three confirmation pairs (see r1/seed.txt). All passed. Combined worst-regime target headroom was 13.95%. The old reference attenuated focal extrema twice, first during ray sampling and then during interpolation back to the planning grid.

The release reference applies a band-limited curvature correction weighted by the local contraction. That change reduced development mask error from 0.13646 to 0.11835 mm and target error from 0.20076 to 0.18559 mm. The earlier mask limits now left over 28% slack. The final calibration tightened mask and target gates, adjusted the skin cap and rebalanced pooled and regime trend limits. The scoring formulas and generator were unchanged. Calibration and earlier trials are excluded from the release tables.

Release hashes are in r1/release.sha256. Three untouched pairs of banks were fixed in advance of replication. They use the first four SHA-256 bytes in big-endian order for the task ID followed by `/r1/replication-N`, with N from 1 to 6. The pairs are (250381198, 1399840755), (3191088582, 1863773302) and (2124467051, 3283320788). Only this seed pair changes in the private generator. The development and validation banks use the same phantom family.

Every pair is scored independently under the full contract. All three pairs contribute equally to the combined validation estimate over 864 unseen scored courses. We average within each named regime before taking the mean and maximum across regimes. Repeat runs check reproducibility and do not contribute extra statistical weight. The 15–24% goal concerns calibration, separate from binary reward. Tables show both the combined estimate and the variation between seed pairs. All release evidence is in r1/release.

**Calibration caveat.** Every pooled margin on every release run falls in the 15–24% interval. The development and combined validation worst-regime margins also fall in that interval. Two of the individual replication caps have slightly more slack. The second pair has 24.33% on mask and the third pair has 25.28% on area. Both are below 28%. The release limits remain as frozen before replication. No pair was dropped or used to refit the oracle.

## Measured margins

Headroom is 100 × (1 − error / limit). Each regime has its own pass condition under the same cap. The binding value for each regime cap is the largest of the six means for that axis. Headroom below uses unrounded errors. Individual regime values and the failed axes for every control are in the JSON evidence.

| Pooled | Limit | Dev | Margin | Validation | Margin |
|---|---:|---:|---:|---:|---:|
| skin | 0.286 | 0.224300 | 21.57% | 0.227057 | 20.61% |
| detail | 0.0498 | 0.039401 | 20.88% | 0.039624 | 20.43% |
| target | 0.234 | 0.185588 | 20.69% | 0.187569 | 19.84% |
| mask | 0.15 | 0.118349 | 21.10% | 0.117371 | 21.75% |
| area | 0.172 | 0.137775 | 19.90% | 0.137538 | 20.04% |
| trend | 0.174 | 0.139232 | 19.98% | 0.142880 | 17.89% |

| Worst | Limit | Dev | Margin | Validation | Margin |
|---|---:|---:|---:|---:|---:|
| skin | 0.308 | 0.244618 | 20.58% | 0.243009 | 21.10% |
| detail | 0.0535 | 0.042018 | 21.46% | 0.043354 | 18.97% |
| target | 0.258 | 0.201220 | 22.01% | 0.200508 | 22.28% |
| mask | 0.162 | 0.125963 | 22.24% | 0.124113 | 23.39% |
| area | 0.2 | 0.160959 | 19.52% | 0.153351 | 23.32% |
| trend | 0.211 | 0.170550 | 19.17% | 0.164478 | 22.05% |

### Validation headroom by independent seed pair

| Pair and gate | Skin | Detail | Target | Mask | Area | Trend |
|---|---:|---:|---:|---:|---:|---:|
| validation pooled | 19.88% | 19.73% | 19.47% | 19.84% | 18.36% | 16.95% |
| validation worst | 20.70% | 18.82% | 21.17% | 21.43% | 20.78% | 22.09% |
| checkB pooled | 20.51% | 20.92% | 19.77% | 23.36% | 21.55% | 20.35% |
| checkB worst | 19.69% | 18.64% | 20.85% | 24.33% | 23.86% | 22.37% |
| checkC pooled | 21.44% | 20.65% | 20.28% | 22.06% | 20.19% | 16.36% |
| checkC worst | 22.92% | 19.44% | 20.90% | 23.15% | 25.28% | 18.48% |

| Dev | Skin | Detail | Target | Mask | Area | Trend |
|---|---:|---:|---:|---:|---:|---:|
| contact | 0.244618 | 0.039797 | 0.201220 | 0.120355 | 0.160959 | 0.170550 |
| eccentric | 0.216684 | 0.038506 | 0.175516 | 0.111698 | 0.125692 | 0.136101 |
| regression | 0.219997 | 0.040076 | 0.191751 | 0.125963 | 0.122997 | 0.124853 |
| flexion | 0.204784 | 0.036391 | 0.164116 | 0.110084 | 0.126592 | 0.121812 |
| scatter | 0.227609 | 0.042018 | 0.184333 | 0.119165 | 0.145154 | 0.137000 |
| mixed | 0.232106 | 0.039618 | 0.196594 | 0.122831 | 0.145254 | 0.145079 |

| Combined | Skin | Detail | Target | Mask | Area | Trend |
|---|---:|---:|---:|---:|---:|---:|
| contact | 0.243009 | 0.039711 | 0.198283 | 0.124113 | 0.153351 | 0.164478 |
| eccentric | 0.224018 | 0.039069 | 0.180215 | 0.112234 | 0.136065 | 0.136909 |
| regression | 0.221613 | 0.040064 | 0.200508 | 0.121842 | 0.126759 | 0.130510 |
| flexion | 0.202282 | 0.036100 | 0.166846 | 0.105745 | 0.120669 | 0.121020 |
| scatter | 0.239915 | 0.043354 | 0.192349 | 0.122017 | 0.146168 | 0.154475 |
| mixed | 0.231504 | 0.039447 | 0.187216 | 0.118274 | 0.142218 | 0.149886 |

## Repeated Docker runs

| Run | Reward | Passed | Suite s | Factor | Startup s | Slowest scan s | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 22/22 | 70.333 | 15.36× | 0.6759 | 1.4582 | 201.13 |
| dev2 | 1.0 | 22/22 | 72.821 | 14.83× | 0.664 | 0.859 | 201.54 |
| validation | 1.0 | 22/22 | 66.805 | 16.17× | 0.3802 | 0.7643 | 198.54 |
| validation2 | 1.0 | 22/22 | 64.735 | 16.68× | 0.2507 | 0.5931 | 197.65 |
| checkB | 1.0 | 22/22 | 69.439 | 15.55× | 0.2791 | 0.612 | 198.65 |
| checkC | 1.0 | 22/22 | 66.429 | 16.26× | 0.6789 | 1.2525 | 201.55 |

Both pairs had byte-identical serialized float64 surfaces across all calls in separate containers. The SHA-256 digests follow.

* dev `5bbc69d6b5108bd1e6ae8acb87b29c2eb67df37163a20a873042eda27892c558`
* validation `0049cb3dcf2061cca27017e0200a799592fb4c82cd27a5bc9efba0230c0c0d2c`

## Private controls

| Control | Reward | Failed regimes | Skin | Detail | Target | Mask | Area | Trend | Time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 6/6 | 1.36417 | 0.23508 | 0.98611 | 0.89750 | 0.47182 | 0.45789 | 263.451 |
| strong_competent_baseline | 0.0 | 6/6 | 0.32947 | 0.04945 | 0.29692 | 0.19263 | 0.21845 | 0.21901 | 92.297 |
| decoupled_or_static | 0.0 | 6/6 | 6.67341 | 0.60400 | 4.78788 | 4.77999 | 7.84189 | 6.68626 | 21.839 |
| standalone_bypass | 0.0 | — | — | — | — | — | — | — | 0.217 |
| nop | 0.0 | — | — | — | — | — | — | — | 0.0 |

The winner was rebuilt from the six recorded edits. Its penultimate source matches the listing in the original log. Docker checks the reconstructed final helper byte for byte, SHA-256 `5ed46fecefea3968b6102a5485567e52f02aa182c000df5c94f0ddecfa141cf2`. The original trial did not retain a separate final file. The control uses the exact suffix with the original singleton-compatible input dimensions. It completed the entire streaming suite and failed numerically. Its common translation model cannot represent bend and twist, its centered radial basis misses the tilted ring axis and it cannot smooth backward from future visits.

The competent baseline estimates tilt and eccentricity, fits cubic splines to centered profile tails, models shell contact with robust iterative fitting, recovers slice pose, maps the result through planning polygon geometry and borrows the previous contour in gaps. The decoupled control uses a threshold crossing, median translation and spatial smoothing. Both completed all calls. The standalone control places the complete working oracle in a separate module. It passes local smoke and fails isolated import. The untouched starter fails the suffix check.

See a-controls/README.md for commands, r1/release for raw logs and r1/release.sha256 for task hashes. Each manual container used the requested tag, automatic removal, two CPUs, four thread variables set to two, no network and 4 GiB memory.
