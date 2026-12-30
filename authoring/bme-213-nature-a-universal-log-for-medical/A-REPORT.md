# Role A repair and Docker validation

## Scope and source integration

The retrospective review links delayed clinical feedback to optical waveforms within an admission. The study's wearable deployment and exact upstream operators are mapped in PROVENANCE.md. Motion transducers, loss intervals and physiological phantoms are synthetic extensions. No patient data, model weights, GPU or network are required.

The fixed worker calls link, PPGRecording.recover and beat_overlay.detect. The reference resolves revisions by event and field and calls the original clinical strata functions. The verifier checks the SHA-256 of audit.py and replay.py. It scores the submitted landmarks through Archive.window_median_beat, medoid_window and middle_beat. A displaced peak can change an 80-point normalized cycle, its window median and the actual recording selected to represent six events. The overlay uses that recording's central pulse and rate against each clean event. The separate executable control leaves the workspace entry points untouched and fails before it can supply a waveform.

## Repair

The initial six-mode delay projection, seventh harmonic and relative phase floor passed all 74 original checks. An additional calibration run still had R8 contour 0.011775 against 0.011. See original.json and initial/calibration.json in evidence/repair. A strong reflection could shift the frequency estimate to double the underlying rate. Overlapping pulse and contact components also biased the gain fit.

The final solver searches each of eleven delays by projecting the conditional residual onto six signed Legendre modes. It excludes curvature stencils crossing optical gaps and fits all five delayed products together at full resolution. The frequency estimate uses support at the fundamental and second harmonic. Seven harmonics retain low-rate closure detail. The algorithm feeds the coherent pulse back into the motion fit with a one-second taper at the ends, then interpolates only the remaining residual across losses on the original grid. The scale-relative phase floor and window scaling preserve small optical signals. The returned trace has unit population deviation.

64 rescalings, identical landmarks, max absolute difference 1.213079681e-08. The private test spans factors 1e−8 through 1e9 and checks phase lock separately.

## Calibration and independent replay

The development suite uses B's unchanged generator and master seed 749182635. Calibration used 103472925. The first validation seed 1808310467 had 25.28% worst timing margin under the intermediate limits. During calibration, one high-noise recording had a large residual after an incorrect conditional delay choice. The solver now jointly refits the five gain curves at each candidate lag when the relative residual exceeds 20%. The first validation seed is therefore treated as additional calibration. The subsequent 1358279931 validation run also passed, with 24.30% worst timing margin. That run informed a final adjustment of the common regime caps. These tests are retained as calibration in initial/ and validation/ under evidence/repair. The final validation seed was fixed before testing the revised limits on that seed.

All ten ceilings were tightened to target 20% binding margin. The event transport, test distribution, loss definitions and averaging hierarchy are unchanged. The public contract now documents the extra linkage and validity pass and worker deadlines. Invalid output during that pass now fails immediately. Interrupted linkage checks no longer report a successful match in the diagnostic text.

The held-out run uses 1467954082 (the first eight hex digits of the task ID SHA-256 interpreted as an integer) in a temporary copy of the generator. We changed the seed before any held-out measurements. Both suites were run twice in clean containers. All 55 unrounded means agreed exactly within each pair. Each run also replays an admission in a fresh process and checks identical groups, samples and landmarks.

Margin is 100 × (1 − loss / limit). For the common regime ceiling, the maximum of the ten means on each axis is binding. Every individual mean is available in the corresponding JSON.

|Lock|Loss|Limit|Development|Margin|Held out|Margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|Trace|0.048|0.03816713|20.49%|0.03851595|19.76%|
|Pooled|Slope|0.0705|0.05601634|20.54%|0.05707914|19.04%|
|Pooled|Timing|0.0945|0.07547885|20.13%|0.07579181|19.80%|
|Pooled|Contour|0.00645|0.00510650|20.83%|0.00513553|20.38%|
|Pooled|Overlay|0.115|0.09203372|19.97%|0.09177747|20.19%|
|Worst regime|Trace|0.0604|0.04667874|22.72%|0.04780566|20.85%|
|Worst regime|Slope|0.081|0.06449383|20.38%|0.06567447|18.92%|
|Worst regime|Timing|0.1055|0.08639465|18.11%|0.08818299|16.41%|
|Worst regime|Contour|0.0071|0.00557967|21.41%|0.00552610|22.17%|
|Worst regime|Overlay|0.129|0.10367515|19.63%|0.09874876|23.45%|

All five held-out pooled margins and four of the five worst-regime margins lie within 18–24%. The narrowest held-out margin is R8 timing at 16.41%, inside the 15–24% requirement. Limits were frozen before this seed ran. These observations describe the measured suites and do not guarantee bounds for every future random seed.

|Exact requirement per run|Development|Held out|
|---|---:|---:|
|Clinical linkage including extra admission|91/91|91/91|
|Valid traces, landmarks and cycles including extra admission|2184/2184|2184/2184|
|Scored representative overlays|360/360|360/360|
|Fresh process replay|24/24|24/24|
|Continuous checks|55/55|55/55|
|Total checks|74/74|74/74|
|Rewards|1, 1|1, 1|

Exact requirements allow zero violations. The cgroup peak covers the entire offline container. The verifier independently samples worker high-water RSS. The table uses shell wall time including verifier startup.

|Run|Seconds|600 s / wall|Peak MiB|Worker MiB|
|---|---:|---:|---:|---:|
|dev1|47.223|12.71×|207.2|141.5|
|dev2|56.227|10.67×|206.9|144.1|
|blind1|47.592|12.61×|208.8|144.4|
|blind2|50.273|11.93×|208.7|144.4|

## Mechanical discrimination

The untouched starter and standalone bypass fail at the invoked linkage entry point. The bypass passes its separate interface smoke. The static implementation resolves the full ledger and uses quadratic fixed multi-lag ridge cancellation. The strong implementation uses 60 time-varying motion regressors, joint iterative harmonic and motion fitting, complex demodulation and systolic landmark detection. It uses the same seven harmonic orders and relative phase protection as the reference. Its broad lag bank lacks the reference's discrete joint delay estimation.

Pooled losses are in Trace, Slope, Timing, Contour, Overlay order. Counts reflect early termination on an unimplemented entry point.

|Control|Passed|Pooled losses|Pooled failures|Regimes failing ≥2|Reward|
|---|---:|---|---|---:|---:|
|nop|5/13|No scored windows|Linkage blocked|—|0.0|
|standalone_bypass|5/13|No scored windows|Linkage blocked|—|0.0|
|decoupled_or_static|19/74|0.9879852, 1.3863934, 4.3922805, 0.1765791, 0.4561928|Trace, Slope, Timing, Contour, Overlay|10|0.0|
|strong_competent_baseline|24/74|0.3028961, 0.4763330, 0.8137032, 0.0412076, 0.1343889|Trace, Slope, Timing, Contour, Overlay|10|0.0|

|Regime|Strong baseline violations|
|---|---|
|R0_baseline_multidelay|Trace, Slope, Timing, Contour|
|R1_harmonic_overlap|Trace, Slope, Timing, Contour|
|R2_strong_quadratic_cross|Trace, Slope, Timing, Contour, Overlay|
|R3_gain_reversal_drift|Trace, Slope, Timing, Contour|
|R4_max_delay_dispersion|Trace, Slope, Timing, Contour, Overlay|
|R5_overlapping_gaps|Trace, Slope, Timing, Contour, Overlay|
|R6_motion_transients|Trace, Slope, Timing, Contour|
|R7_tachycardia_high_rate|Trace, Slope, Timing, Contour|
|R8_bradycardia_deep_reflection|Trace, Slope, Timing, Contour, Overlay|
|R9_combined_stress_shift|Trace, Slope, Timing, Contour, Overlay|

## Native Harbor 0.28.0

|Agent|Reward|Checks passed|Verifier seconds|Exceptions|
|---|---:|---:|---:|---:|
|oracle|1.0|74/74|49.797|0|
|nop|0.0|5/13|0.666|0|

A separate regression used B’s original verify.py with the same unchanged population generator. It returned 1.0 on all 74 checks, with exactly the same regime means as the revised grader. The edge-check.log probe confirmed that an invalid landmark in the extra admission fails before any scored admission.

Reproduce the final gate with ./final-runs in this directory. The runs use two CPUs and the authorized ARM64 image. The public audit checks file hashes, executable bits, syntax, anonymity, consistency of the published limits and retention of the license outside the build context. Only CONTRACT.md changed on the public surface. The single smoke remains an interface check. Evidence comes from synthetic admissions and Docker runs. No clinical or frontier-model evaluation is claimed.
