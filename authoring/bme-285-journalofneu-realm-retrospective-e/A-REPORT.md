# Role A engineering report

## System

The task extends the causal deployment problem in §5 to degrading electrodes. It uses 100 Hz, 96-contact intracortical fields and velocity on a shared clock. Minimum-jerk pulses drive directional populations with distributed leads and delays, along with speed, slow cortical fields, modulated rhythms, spatial mixing and local noise. Each calibration uses eight intact five-second windows. Six independent held-out lanes run for 500 ticks per regime. There are 36,000 test frames and 3,456,000 contact readings. Contamination varies within windows and includes correlated gain drift, bank polarization transients, shared pickup, held values, isolated bursts and missing blocks. These are synthetic deployment stress tests. They do not validate clinical safety.

The two stage workers receive numeric frames through separate synchronous pipes. A response commits before the next frame is sent. Only the probe sees calibration kinematics. Only restored test fields reach the probe. No training convergence or timing score is involved. Both submission sites are extensions of cleaned upstream modules. Fixed source prefixes, support files and learned parameters are digest checked. The scoring process compiles only the pinned prefixes. The neural lock runs the actual ten-layer distilled causal encoder and released tokenizer on two seeded complete windows per session, paired with intact counterparts. The other five locks cover every window. The upstream per-axis coefficient of determination is called on all movement outputs. Private parity.py checked the 4,857,365 exported scalars and an entire 500-frame output against the original model, then changed frames 251 through 499 and verified an identical prefix. See PROVENANCE.md for the weight origin and adaptation boundaries.

The reference fits a calibration subspace, a four-lag transition and innovation precision. An iteratively reweighted joint fit estimates neural coordinates, global pickup and bank offsets under a changing observation matrix. Bounded residuals update per-contact gain, offset and trust. The readout uses the upstream within-window past_context on calibrated coordinates. It learns velocity, speed and derivatives together and couples speed-dependent shrinkage to an increment predictor. The derivative tracking was introduced after the initial control failed only on low-speed error. Seed 5693028 was used as a second calibration check. Before the final independent run we tightened the limits for live evaluation without changing the algorithm or generator. The calibration logs retain the earlier thresholds.

## Two independent locks

Margins use 100 × (limit − measured) / limit. The first table compares unweighted session means, the second compares the largest individual error per axis. Structural requirements are exact and have no percentage tolerance.

| Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Missing | 0.32 | 0.2629860 | 17.82% | 0.2623922 | 18.00% |
| Live | 0.285 | 0.2323798 | 18.46% | 0.2305907 | 19.09% |
| Feature | 0.0133 | 0.0106827 | 19.68% | 0.0100101 | 24.74% |
| Motor | 0.238 | 0.1929232 | 18.94% | 0.1873460 | 21.28% |
| Slow | 0.1225 | 0.1001623 | 18.23% | 0.0960480 | 21.59% |
| Change | 0.028 | 0.0226162 | 19.23% | 0.0229499 | 18.04% |

| Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Missing | 0.35 | 0.2901199 | 17.11% | 0.2866107 | 18.11% |
| Live | 0.313 | 0.2593144 | 17.15% | 0.2490892 | 20.42% |
| Feature | 0.0179 | 0.0151341 | 15.45% | 0.0123613 | 30.94% |
| Motor | 0.272 | 0.2201856 | 19.05% | 0.2060472 | 24.25% |
| Slow | 0.151 | 0.1171232 | 22.43% | 0.1257617 | 16.71% |
| Change | 0.034 | 0.0285278 | 16.09% | 0.0277608 | 18.35% |


Five of six pooled axes fall inside 15–24% on both suites. All six do on development. The fresh feature loss has 24.74% pooled margin and its secondary cap has 30.94% margin. The fresh motor cap has 24.25%. The tighter lock on each axis is the smaller of the two margins. The widest such margin is 24.74%. The feature cap binds on development at 15.45%. Tightening it to force a 24% margin on the fresh maximum would leave only about 7% on development. We retained it to protect the 15% floor and did not fit the limits to the last seed. In particular the cap applies to each individual session and the mean cannot be used to excuse a broken regime.

All four oracle runs passed the two changed suffix checks, fixed file digests, 12/12 complete sessions, 6,000 synchronous calls per stage, shapes, finiteness and component bounds (6 field, 5 velocity). No safety violation is permitted. The single smoke check has no accuracy threshold. Contract audit covered zero-based synchronous frames, per-window reset, calibration scaling, reference, no padding contacts, initial context, lane order, exact thresholds and the inclusive slow boundary. No ranking or ties occur.

## Control evidence

| Control | Reward | Pooled breaches | Sessions failing any cap | Sessions failing multiple caps |
|---|---:|---|---:|---:|
| nop | 0.0 | Unchanged starter | — | — |
| standalone_bypass | 0.0 | Unchanged starter | — | — |
| decoupled_or_static | 0.0 | Missing, Live, Feature, Motor, Slow, Change | 12 | 12 |
| strong_competent_baseline | 0.0 | Missing, Live, Slow, Change | 12 | 6 |

The standalone control adds a median-referenced ridge decoder outside the required modules. The static control uses intact spatial covariance, projection and instantaneous ridge. The strong control learns signal rank from calibration, fits an autoregressive three-lag predictor, excludes missing and stuck contacts, jointly estimates common offset and latent coordinates with five Huber reweightings and a regularized innovation prior, then uses an eleven-frame causal ridge probe with left edge replication. All controls are retained under a-controls. These control experiments measure discrimination, not a live frontier agent pass rate.

| Strong control | Missing | Live | Feature | Motor | Slow | Change | Individual breaches |
|---|---:|---:|---:|---:|---:|---:|---|
| sequential | 0.2730117 | 0.2457290 | 0.0099170 | 0.1578506 | 0.1542397 | 0.0242599 | Slow |
| radial | 0.3372629 | 0.3064675 | 0.0151915 | 0.2760720 | 0.2353185 | 0.0390391 | Motor, Slow, Change |
| block | 0.3065338 | 0.2682714 | 0.0109794 | 0.2169670 | 0.2140445 | 0.0293024 | Slow |
| motion | 0.3671093 | 0.3348334 | 0.0208477 | 0.2822566 | 0.2585215 | 0.0376319 | Missing, Live, Feature, Motor, Slow, Change |
| impedance | 0.3532580 | 0.3174615 | 0.0138471 | 0.2319775 | 0.1888434 | 0.0347420 | Missing, Live, Slow, Change |
| pops | 0.3221823 | 0.2825094 | 0.0123077 | 0.2251526 | 0.2174600 | 0.0339650 | Slow |
| beta | 0.3003585 | 0.2665780 | 0.0108768 | 0.2243555 | 0.2153749 | 0.0303489 | Slow |
| reference | 0.3223498 | 0.2859377 | 0.0129850 | 0.2441512 | 0.2455294 | 0.0285534 | Slow |
| ballistic | 0.2903845 | 0.2595897 | 0.0094975 | 0.1895347 | 0.1713445 | 0.0342780 | Slow, Change |
| flat | 0.3038708 | 0.2738738 | 0.0134138 | 0.2008516 | 0.1887864 | 0.0305816 | Slow |
| correction | 0.3215187 | 0.2848131 | 0.0120655 | 0.2276817 | 0.1982076 | 0.0384906 | Slow, Change |
| mixed | 0.3504519 | 0.3146869 | 0.0150275 | 0.2156848 | 0.2058973 | 0.0293253 | Missing, Live, Slow |
| Static pooled | 0.5309242 | 0.4486659 | 0.0376293 | 0.4181365 | 0.3338661 | 0.1794001 | Missing, Live, Feature, Motor, Slow, Change |
| Strong pooled | 0.3206910 | 0.2867293 | 0.0130797 | 0.2243780 | 0.2077973 | 0.0325432 | Missing, Live, Slow, Change |


## Reproducibility

Built the required dev image from the ARM64 base and used the private run wrapper with two CPUs, thread limits, 3 GiB cgroup, no network and no GPU. Harbor 0.28.0 parsed the task. The independent suite uses a different seed for calibration, targets, sensing, faults and feature-audit samples. Both runs of a suite use the same seed. All twelve rows agree exactly between repeats on each suite. Logs give unrounded errors, elapsed time through the last score and cgroup peak bytes.

| Run | Reward | Seconds through last score | Timeout factor | Peak GiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 85.7 | 7.0× | 1.043 |
| dev2 | 1.0 | 86.81 | 6.9× | 1.045 |
| fresh1 | 1.0 | 87.2 | 6.9× | 1.045 |
| fresh2 | 1.0 | 98.02 | 6.1× | 1.039 |

Dev seed 241905, fresh seed 71044693. Run ./run oracle for dev and ./run oracle "$PWD/blind" for fresh after rebuilding.

### Deployment checks

Image bmebench-a-bme-285-journalofneu-realm-retrospective-e:dev built as sha256:ef77ad2ac66cf4e9ee6e5e58bcc6bebbe72661cfa3e8bbe9c93ec81568897613. Scripts verify_public.py and report.py check the public hashes and contract thresholds. The verifier timeout factor is measured to the last scored window. Process teardown and Docker startup are excluded.

### Per-session reference results

| Dev | Missing | Live | Feature | Motor | Slow | Change |
|---|---:|---:|---:|---:|---:|---:|
| sequential | 0.2451906 | 0.2179300 | 0.0094990 | 0.1665409 | 0.0775323 | 0.0180774 |
| radial | 0.2743328 | 0.2429777 | 0.0118722 | 0.2201856 | 0.1074173 | 0.0285278 |
| block | 0.2638901 | 0.2355428 | 0.0123624 | 0.2155084 | 0.1133608 | 0.0205608 |
| motion | 0.2901199 | 0.2593144 | 0.0151341 | 0.2189270 | 0.1171232 | 0.0257534 |
| impedance | 0.2633501 | 0.2247540 | 0.0079185 | 0.1650236 | 0.1107451 | 0.0232463 |
| pops | 0.2625743 | 0.2364262 | 0.0112925 | 0.1952203 | 0.0862339 | 0.0234751 |
| beta | 0.2502575 | 0.2237365 | 0.0096244 | 0.1978511 | 0.1012091 | 0.0225003 |
| reference | 0.2646558 | 0.2332775 | 0.0107534 | 0.1959582 | 0.1142431 | 0.0204351 |
| ballistic | 0.2430983 | 0.2152357 | 0.0077783 | 0.1755422 | 0.0690458 | 0.0244235 |
| flat | 0.2579659 | 0.2207337 | 0.0105367 | 0.1686756 | 0.0980168 | 0.0215167 |
| correction | 0.2607986 | 0.2299087 | 0.0101030 | 0.1914538 | 0.0956789 | 0.0232137 |
| mixed | 0.2795978 | 0.2487205 | 0.0113176 | 0.2041924 | 0.1113413 | 0.0196645 |

| Fresh | Missing | Live | Feature | Motor | Slow | Change |
|---|---:|---:|---:|---:|---:|---:|
| sequential | 0.2472901 | 0.2199140 | 0.0098308 | 0.1737142 | 0.0706519 | 0.0184151 |
| radial | 0.2866107 | 0.2490892 | 0.0106750 | 0.1920206 | 0.1172223 | 0.0277608 |
| block | 0.2684238 | 0.2309469 | 0.0109946 | 0.1921885 | 0.1015523 | 0.0190014 |
| motion | 0.2738181 | 0.2429516 | 0.0123613 | 0.2060472 | 0.1257617 | 0.0237657 |
| impedance | 0.2591555 | 0.2226569 | 0.0073176 | 0.1643054 | 0.1025057 | 0.0194810 |
| pops | 0.2619086 | 0.2345737 | 0.0103499 | 0.2039248 | 0.0890130 | 0.0242895 |
| beta | 0.2588468 | 0.2329731 | 0.0095578 | 0.2037104 | 0.0956632 | 0.0273741 |
| reference | 0.2597024 | 0.2259213 | 0.0109473 | 0.1743636 | 0.0868866 | 0.0190391 |
| ballistic | 0.2551089 | 0.2220913 | 0.0096749 | 0.1880750 | 0.0770231 | 0.0254302 |
| flat | 0.2580679 | 0.2233512 | 0.0097252 | 0.1684549 | 0.0973256 | 0.0229645 |
| correction | 0.2540433 | 0.2251956 | 0.0096303 | 0.1911923 | 0.0868140 | 0.0274420 |
| mixed | 0.2657304 | 0.2374231 | 0.0090561 | 0.1901548 | 0.1021568 | 0.0204359 |
