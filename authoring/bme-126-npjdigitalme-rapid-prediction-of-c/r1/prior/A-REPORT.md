# Role A repair of the ventricular activation task

## Evidence and scope

This CPU task couples a fixed geometric integral on irregular samples to anisotropic ventricular conduction, three-beat inverse mapping and delayed dual-site lead selection. The seed suggested GPU execution. Native ARM64 CPU execution suffices with no downloads or training. See PROVENANCE.md for the full paper and code crosswalk. The physical surrogate models first arrival, with no claim of cellular simulation, learned spectral inference or clinical validation.

Role B's 24 hearts span 12 paired regimes, including acquisition drift, early and late clutter, missing detections, fiber reversal and substrate contrast. They have 1080–1530 nodes, 8952–12750 segments, 210–240 contacts, 120–255 possible foci and 16–61 permitted leads. The parent verifies both module prefixes, runs the retained CRSNeighborFormat and IntegralTransform on the imaging cloud and supplies projected fiber dyads and tissue fractions. The worker traces the submitted segment response, ModelInference.run, predict, set_Diso and set_pacingsite on each case and checks input immutability. The parent recomputes every field, completion time and lead outcome with its own graph calculation. This shared root container checks ordinary integration but cannot isolate hostile code.

## Failure and repair

The original solve reproduced material 3.916427384829255 and baseline 0.8710301841201857 on seed 704620 in Docker. Focus 599 was correct. The fifth conductivity was 1.98941 versus 1.83116. The original coarse fit repeatedly hit the upper bound, and extra fine steps alone still gave material 3.22654. Modeling only independent clocks overweights smooth drift. A spatial correction alone improved heart 10 but failed on the higher-jitter heart 16.

The final joint fit eliminates a spatially correlated clock field with an independent contact component. It estimates jitter from selected within-contact differences, scaling a regional contrast penalty for weakly observed tissue. Two joint starts, one probe-based and one reinitialized from all beats, compete on integrated observation likelihood. The latter addresses poor initial assignments found in an additional development set starting at 925371. Near the end of the fit, soft edges of the permitted clutter intervals also supply timing information. The solver uses only the current case. Segment physics and lead optimization remain unchanged.

## Calibration and limits

The final reference passed Role B's original verifier unchanged (hold, 26/26). For heart 10 it recovered focus 599 and scored material 1.142368, baseline 0.209964, paced 0.170096 and peaks 0.360093 ms. The original verifier's pooled physical errors were 0.766088, 0.172040, 0.186932 and 0.218733. All six maximum errors and means met the 15% floor with the original ceilings.

Role B requested preservation of the public ceilings. The author's binding-axis calibration requirement called for tightening after the improved oracle exceeded 28% headroom. Only four pooled ceilings changed, all downward, from 1.15, 0.24, 0.255 and 0.36. See repair/frozen-verify.py and frozen-contract.md for the originals. The generators, seeds, shuffle, per-heart bounds, discrete criteria, aggregation, worker and test entry point were preserved. The final calibration used the measured errors from both suites. The extra hearts were unseen by the frozen solver when first evaluated. The second run tests repeatability. Keep the larger individual guards and rank tolerances as safety checks given the variability of isolated outliers and discrete counts.

All reported percentages use 100 × (1 − error / ceiling) on unrounded metrics. The first four pooled axes bind. Regret is a discrete choice constraint. The absolute cap remains 0.41 ms even when two near-tied leads exchange order. The fresh maximum uses 87.88% of that cap (12.12% gap), outside the continuous metrics. All 24 true foci, edge checks, forward maps, input checks, predicted optima and regret checks must pass per suite. No fractional reward is awarded.

The final verification uses the Role B suite starting at 704610 and a disjoint 24-heart draw starting at 347920. The same 12 regime definitions and permutation are used. Each seed is the start plus the subject index. Only the temporary verifier copy in the fresh container changes its seed.

## Other development observations

The calibration is specific to these two suites. It does not guarantee feasibility on arbitrary reseeding. An exploratory set starting at 813062 exposed a focus error in late clutter. Projecting a free global intercept out of the probe Jacobian as a second initialization recovered node 62 instead of 970 (repair/recheck.log). In that same exploratory set, seed 813068 remains a counterexample. The true intrinsic site is about 1 mm from one probe and the other probe is also near the apex. The correct focus was found, but the nearly redundant timing differences poorly constrain the overall speed. Material 2.365 and baseline 1.024 exceed the ceilings. The final isolated replay retained the same estimates. No such subject was removed from either graded suite. When designing additional experiments, report calibration geometry and check identifiability independently.

## Docker gate

Run ./run-gate.sh in this authoring directory. Image bmebench-a-bme-126-npjdigitalme-rapid-prediction-of-c:dev (sha256:728de14389e93628ea2448b32ead9004586aa877b2425cb8f9a6d7cd383a358f) on linux/arm64, network disabled, 2 CPUs, memory and memory plus swap both capped at 3 GiB. Raw results, reward files, elapsed verifier seconds and whole-container cgroup peaks are under repair/ in directories named for the runs. No native Harbor rerun is claimed. The 600-second timeout exceeds four times every measured final oracle run. Both repeats match the corresponding original-ceiling runs on every case and metric apart from resource measurements.

| Axis | Scope | Ceiling | dev1 | fresh1 |
|---|---|---:|---:|---:|
| material | mean | 1.007 | 0.766088 (23.92%) | 0.845940 (15.99%) |
| material | max | 2.23 | 1.544224 (30.75%) | 1.859634 (16.61%) |
| baseline | mean | 0.222 | 0.172040 (22.50%) | 0.181404 (18.29%) |
| baseline | max | 0.64 | 0.394028 (38.43%) | 0.506764 (20.82%) |
| paced | mean | 0.235 | 0.186932 (20.45%) | 0.188663 (19.72%) |
| paced | max | 0.77 | 0.419407 (45.53%) | 0.457397 (40.60%) |
| peaks | mean | 0.26 | 0.218733 (15.87%) | 0.199326 (23.34%) |
| peaks | max | 1.07 | 0.376792 (64.79%) | 0.528443 (50.61%) |
| false_accept | mean | 1.85 | 0.771304 (58.31%) | 1.117592 (39.59%) |
| false_accept | max | 4.35 | 2.802102 (35.58%) | 3.479853 (20.00%) |
| miss | mean | 1.55 | 0.588812 (62.01%) | 0.874367 (43.59%) |
| miss | max | 4.9 | 1.769912 (63.88%) | 3.302752 (32.60%) |
| regret | max | 0.41 | 0.000000 | 0.360312 |

| Run | Reward | Passed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|
| nop | 0.0 | 0/26 | 8.676 | 671109120 |
| standalone_bypass | 0.0 | 0/1 | 4.977 | 319942656 |
| decoupled_or_static | 0.0 | 1/26 | 14.734 | 725008384 |
| soft_assignment | 0.0 | 20/26 | 21.497 | 723247104 |
| strong_competent_baseline | 0.0 | 15/26 | 40.172 | 732807168 |
| dev1 | 1.0 | 26/26 | 61.616 | 756011008 |
| dev2 | 1.0 | 26/26 | 46.877 | 758960128 |
| fresh1 | 1.0 | 26/26 | 54.775 | 749469696 |
| fresh2 | 1.0 | 26/26 | 49.901 | 749580288 |

## Negative controls

The untouched starter raises NotImplementedError in the segment response. The standalone replacement now actually runs its own complete prediction interface and passes smoke. The parent rejects the replaced predict prefix. The static control estimates a single speed, fits a focus and chooses ranks by residual. The additional soft-assignment control alternates rank and regional fits with a shared clock. The primary strong control in a-controls/paired reproduces Role B's independent solver. It combines bounded robust nonlinear least squares, paired differences, a 12-site shortlist, enumeration of all 64 rank/dropout combinations, alternating refits and exact lead optimization.

The strong control failed ten individual hearts across eight regimes and all six pooled checks. Six regimes failed multiple axes on at least one heart (dilated, early, late, loss, low twist, slow sector). The soft-assignment solver failed five hearts across four regimes. No claim of measured frontier agent performance is made.
