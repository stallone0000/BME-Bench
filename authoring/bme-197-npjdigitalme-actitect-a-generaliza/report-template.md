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

@AUDIT@

## Quantitative results

Headroom is 100 × (1 − error / ceiling). Worst means the largest two-record regime mean for that metric. All comparisons use full precision. The four continuous waveform and feature errors are the binding pooled axes. Extent measures discrete tick disagreements and can jump when one group crosses a duration or merge boundary.

| Metric | Ceiling | Dev | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
@AXES@

@INTERPRET@

| Physical or discrete check | Required | Dev | Fresh |
| --- | --- | --- | --- |
@PHYSICAL@

## Negative controls

All controls pass the interface smoke. Nop leaves both starters in place. The standalone control imports a full alternative estimator outside the package. Both stop at the edit check. Static and strong use symmetric thermal calibration, time-aware divided differences for impulses and spline alignment. Both use all 16 causal taps, matching filters for regression and full-band subtraction. Static fits one global transfer. Strong uses overlapping 4.71 and 8.71 second robust fits, confidence-weighted Hann blending and local noise shrinkage. The additional gravity control runs the independent 90 second sliding Huber fit with low-pass orientation and per-axis coupling. Its original source is reused through the private installer.

| Control | Checks passed | Quiet | Active | Detail | Energy | Extent | Failed regimes | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
@CONTROLS@

| Strong competent baseline regime | Quiet | Active | Detail | Energy | Extent | Exceeded ceilings |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
@REGIMES@

## Reproduction and timing

From this private directory build ../../tasks/@ID@/environment with Docker tag bmebench-a-@ID@:dev. Run the following commands.

```bash
./run-suite.sh dev1 dev2 unseen1 unseen2
./run-suite.sh nop standalone_bypass decoupled_or_static strong_competent_baseline strong_gravity_baseline
./run-suite.sh original audit audit_unseen
python3 check_public.py
python3 summarize.py
```

Each run uses an automatically removed, offline ARM64 container with two CPUs, four thread limits of two, no GPU and 3 GiB memory with no additional swap. The whole verifier has 600 seconds. Times below include launching the test script through reward generation. Peak memory is measured by the cgroup including the smoke check. The grader separately enforces summed process RSS. Raw JSON and logs are in runs/repair/. The original verifier checksums are in b-original.sha256. The final oracle was also tested against those original limits in the original job with the independent verifier restored and checked by SHA-256. Trial tuning used an additional development seed of 118728063.

@SEEDS@

| Run | Reward | Seconds | Peak MiB | Timeout ratio |
| --- | ---: | ---: | ---: | ---: |
@TIMING@

@HARBOR@

This handoff records local technical readiness for independent review. No live frontier solver trial was run.
