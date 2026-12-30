# Role A repair report

## Decision and scope

CPU-only wearable signal reconstruction in T08_BSWS. This report supersedes the earlier private phantom results. The current grader is the independent 12-regime implementation. The generator, worker, grading formulas, physical checks, number of cases and integration gates are preserved. The only verifier edits tighten the ten error ceilings, mirrored in the public contract. The public text also spells out the lag endpoints, the time of the posture and contact terms, the repeat tolerance and the internal time and memory checks.

The supplied full paper, code availability statement and pinned source support a standalone preprocessing evaluation. PROVENANCE.md lists the exact mappings and license restrictions. This is a local engineering evaluation on phantoms. It provides no patient-level classification, performance claim on humans or redistribution clearance.

## What changed

The original independent run passed 41 of 69 checks. Its regression treated legitimate bed motion below 1.55 Hz differently on the two sides of the fit and omitted the 130–150 ms tail. A fixed contact interval truncated strong changes, and the ridge pulled the ratio toward one when bursts withheld information.

* The oracle retains the stationary epoch selection and robust symmetric thermal calibration. It uses timestamp-aware polynomial prediction to remove isolated impulses. The rejection cutoffs now preserve more rapid physiological strokes at low sample rates.
* Low-pass gravity defines the moving frame. Sixteen zero-padded causal inputs from the present through 150 ms each have a fixed term and three current gravity terms per output. The same high-pass operator filters the wrist and every design column for the robust fit. Cancellation uses the original, unfiltered design.
* Local vibration projections use quiet, excited anchors with a three-box smoothing kernel. Each estimate is assigned its energy-weighted time. Interpolation bridges masked spans and holds the nearest anchor at the ends. With no anchors the previous estimate is retained. Normalization transfers the mean into the coefficients and preserves the product. There is no fixed upper or lower gain clamp.
* Estimated bed motion is sampled back onto the original irregular clock and removed before interpolating over packet gaps. A band-limited correction from forward spline sampling reduces round-trip amplitude loss. Quiet intervals use spectral noise suppression, while high-amplitude motion retains its detail.

## Real system execution

The two editable modules are installed in place by solve.sh. The persistent worker requires the upstream package paths, calls wrist.pipeline.process and repeats its first input after 24 devices. The scorer checks six protected hashes. It measures the reconstructed trace and bed-free reference with the upstream zero-phase bandpass, time-indexed hit grouping, dtype helper and RMS magnitude feature. Masks determine which samples enter quiet, active and difference errors. Reference spans determine the energy comparison, and the two independent masks determine extent. An executable outside the package cannot replace these calls.

Each regime has two recordings. The 10–45 minute excerpts vary pose changes, timing, packet gaps, impulsive faults, sensor thermal response, tremor, burst frequency and contact. Inputs include broadband and drifting bed vibration, fixed and gravity-linear causal paths, spline sampling, quantization and noise. The worker receives observations only. The private audit independently recomputes filtering with 27-sample odd padding, groups threshold hits, applies the duration gates and checks the RMS results.

Reference and reconstructed bout counts were 466 and 466 in development and 463 and 465 on the fresh suite. The fixed operators agreed with the independent implementation on all 96 traces. With a broadband input plus a 1.05 Hz line and pure lag 15, mean cancellation error was 0.004156 mg. Two fully masked 50 s gaps in a linear contact sweep from 0.15 to 2.35 produced maximum absolute interpolation error 2e-14. The zero-input and no-anchor checks also passed.

## Quantitative results

Headroom is 100 × (1 − error / ceiling). Worst means the largest two-record regime mean for that metric. All comparisons use full precision. The four continuous waveform and feature errors are the binding pooled axes. Extent measures discrete tick disagreements and can jump when one group crosses a duration or merge boundary.

| Metric | Ceiling | Dev | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled Quiet | 2.48 | 1.964369 | 20.79% | 1.960586 | 20.94% |
| Pooled Active | 6.00 | 4.795329 | 20.08% | 4.742539 | 20.96% |
| Pooled Detail | 3.25 | 2.551123 | 21.50% | 2.515537 | 22.60% |
| Pooled Energy | 0.47 | 0.369728 | 21.33% | 0.360224 | 23.36% |
| Pooled Extent | 0.43 | 0.311327 | 27.60% | 0.350551 | 18.48% |
| Worst Quiet | 2.84 | 2.058597 | 27.51% | 2.107577 | 25.79% |
| Worst Active | 7.55 | 6.142621 | 18.64% | 5.469475 | 27.56% |
| Worst Detail | 4.32 | 3.551660 | 17.79% | 2.928593 | 32.21% |
| Worst Energy | 0.80 | 0.618311 | 22.71% | 0.426329 | 46.71% |
| Worst Extent | 1.42 | 1.026487 | 27.71% | 0.817805 | 42.41% |

All four continuous pooled errors have 20.08% to 23.36% headroom across these two suites. Every pooled and worst-regime margin exceeds 15%. Development tick extent has 27.60% headroom. Some secondary worst-regime margins on the fresh draw exceed 28%, especially RMS and extent. These are safeguards against a single poor regime. The same limits apply to both draws and remain unchanged after the fresh run. The strong competent control misses 5 regimes on at least two axes each and all five pooled ceilings.

| Physical or discrete check | Required | Dev | Fresh |
| --- | --- | --- | --- |
| Signed pose error (mg) | ≤ 4 | 0.417660 (89.56%) | 0.337327 (91.57%) |
| Mean unfiltered error (mg) | ≤ 10 | 2.777367 (72.23%) | 2.875791 (71.24%) |
| Peak norm (g) | ≤ 4 | 2.225185 (44.37%) | 2.170723 (45.73%) |
| Eigenvalues | [0.75, 1.25] | [0.90116, 1.13455] | [0.89404, 1.14791] |
| Maximum asymmetry | ≤ 1e−8 | 0 | 0 |
| Integration and required edits | 2 | 2/2 | 2/2 |
| Calibration and trace checks | 48 | 48/48 | 48/48 |
| Regimes and pooled checks | 12 + 5 | 17/17 | 17/17 |
| Repeat and resource checks | 2 | 2/2 | 2/2 |
| Overall | Both runs | 69/69 twice | 69/69 twice |

## Negative controls

All controls pass the interface smoke. Nop leaves both starters in place. The standalone control imports a full alternative estimator outside the package. Both stop at the edit check. Static and strong use symmetric thermal calibration, time-aware divided differences for impulses and spline alignment. Both use all 16 causal taps, matching filters for regression and full-band subtraction. Static fits one global transfer. Strong uses overlapping 4.71 and 8.71 second robust fits, confidence-weighted Hann blending and local noise shrinkage. The additional gravity control runs the independent 90 second sliding Huber fit with low-pass orientation and per-axis coupling. Its original source is reused through the private installer.

| Control | Checks passed | Quiet | Active | Detail | Energy | Extent | Failed regimes | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| nop | 0/1 | — | — | — | — | — | entry | 0.0 |
| standalone_bypass | 0/1 | — | — | — | — | — | entry | 0.0 |
| decoupled_or_static | 28/69 | 48.926494 | 50.117553 | 30.693680 | 7.943618 | 166.319311 | 12 | 0.0 |
| strong_competent_baseline | 56/69 | 2.834685 | 7.065572 | 4.595309 | 0.600503 | 0.764701 | 8 | 0.0 |
| strong_gravity_baseline | 45/69 | 7.332879 | 8.477452 | 5.624691 | 0.589545 | 1.483838 | 12 | 0.0 |

| Strong competent baseline regime | Quiet | Active | Detail | Energy | Extent | Exceeded ceilings |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 01_nominal_balanced | 2.643381 | 8.527339 | 5.195704 | 0.654603 | 0.408259 | Active, Detail |
| 02_low_rate_offgrid_80hz | 2.792900 | 8.903806 | 6.247474 | 1.044296 | 0.291681 | Active, Detail, Energy |
| 03_high_rate_jitter_120hz | 2.719958 | 9.089309 | 6.009012 | 0.633716 | 0.240570 | Active, Detail |
| 04_severe_packet_gaps | 2.806105 | 6.828520 | 4.224361 | 0.451899 | 1.016884 | none |
| 05_heavy_impulsive_faults | 2.682482 | 6.407922 | 3.971743 | 0.746083 | 0.059473 | none |
| 06_extreme_calib_thermal | 2.773699 | 6.757872 | 4.317013 | 0.485369 | 1.274844 | none |
| 07_drifting_narrowband_bed | 2.869326 | 6.174982 | 4.057397 | 0.513059 | 1.922225 | Quiet, Extent |
| 08_long_causal_memory_bed | 2.616336 | 6.001289 | 3.823551 | 0.370492 | 0.302987 | none |
| 09_rapid_posture_rolls | 2.805906 | 7.109014 | 5.026456 | 0.663194 | 1.036741 | Detail |
| 10_strong_contact_drift | 2.843849 | 6.267447 | 4.088760 | 0.564760 | 1.143558 | Quiet |
| 11_subtle_tremor_and_twitches | 3.434758 | 6.036549 | 3.845698 | 0.596069 | 1.119717 | Quiet |
| 12_long_horizon_combined_stress | 3.027525 | 6.682810 | 4.336543 | 0.482494 | 0.359477 | Quiet, Detail |

## Reproduction and timing

From this private directory build ../../tasks/bme-197-npjdigitalme-actitect-a-generaliza/environment with Docker tag bmebench-a-bme-197-npjdigitalme-actitect-a-generaliza:dev. Run the following commands.

```bash
./run-suite.sh dev1 dev2 unseen1 unseen2
./run-suite.sh nop standalone_bypass decoupled_or_static strong_competent_baseline strong_gravity_baseline
./run-suite.sh original audit audit_unseen
python3 check_public.py
python3 summarize.py
```

Each run uses an automatically removed, offline ARM64 container with two CPUs, four thread limits of two, no GPU and 3 GiB memory with no additional swap. The whole verifier has 600 seconds. Times below include launching the test script through reward generation. Peak memory is measured by the cgroup including the smoke check. The grader separately enforces summed process RSS. Raw JSON and logs are in runs/repair/. The original verifier checksums are in b-original.sha256. The final oracle was also tested against those original limits in the original job with the independent verifier restored and checked by SHA-256. Trial tuning used an additional development seed of 118728063.

Development uses base 202619700. An initial additional draw (2705177770) passed all checks but exposed inadequate worst-case margins in the contact regime. It became a regression test. Twelve robust iterations and separate 128/256-tick windows for active and quiet spectral filtering restored the margins on that draw (trial_multi_contact). The final independent base 493113809 was drawn after freezing the numerical implementation and ceilings. Only the generator base changes in a disposable container. All sensor, wrist, bed and sample streams change for each recording. The two executions per suite match exactly for every logged numerical measurement apart from timing and resource use. The worker also reproduced both arrays exactly in the post-suite check.

| Run | Reward | Seconds | Peak MiB | Timeout ratio |
| --- | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 31.202 | 910.83 | 19.23× |
| dev2 | 1.0 | 40.734 | 913.37 | 14.73× |
| unseen1 | 1.0 | 32.867 | 915.23 | 18.26× |
| unseen2 | 1.0 | 37.819 | 914.85 | 15.87× |
| nop | 0.0 | 0.562 | 89.03 | 1067.62× |
| standalone_bypass | 0.0 | 1.223 | 88.79 | 490.60× |
| decoupled_or_static | 0.0 | 18.096 | 514.36 | 33.16× |
| strong_competent_baseline | 0.0 | 20.993 | 489.06 | 28.58× |
| strong_gravity_baseline | 0.0 | 84.328 | 419.35 | 7.12× |

Native Harbor 0.28.0 jobs under runs/repair/harbor returned oracle reward 1.0 (69/69, 41.107 s, 1046.30 MiB summed peak RSS) and nop reward 0.0 at integrity, with zero errored trials. Reproduce with harbor run -p ../../tasks/bme-197-npjdigitalme-actitect-a-generaliza -a oracle -n 1 --force-build --delete, then use -a nop for the starter.

This handoff records local technical readiness for independent review. No live frontier solver trial was run.
