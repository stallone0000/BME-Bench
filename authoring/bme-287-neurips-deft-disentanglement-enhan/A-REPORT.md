# Role A verification record

## What runs

This benchmark isolates the post-encoder inference problem from the 2026 paper. Each run generates 4,032 subject trials in twelve recording regimes. There are 48 calibration and 288 disjoint evaluation subjects per regime, with 16 one-second EEG patches per trial at 200 Hz over 16 electrodes. The query labels remain in the grader. No recorded patient data, training convergence, foundation checkpoint or external service enters the result. This is a signal recovery benchmark. It makes no inference about clinical accuracy.

The phantom synthesizes independent quadratures in mu and beta bands with variable suppression onset, amplitude, side, duration and rebound. A subject baseline modulates the dynamic log amplitude. Each subject has three overlapping cortical fields and two interfering fields. Unknown per-electrode gains drift during the trial. White amplifier noise, step artifacts, bursts and disconnected electrodes complicate recovery. A narrow suppression estimate can lose onset detail. Broader smoothing can suppress lateral contrasts. A biased resting estimate can fit the observed mixture while assigning the wrong amplitude to the response.

The private regime indices follow tests/phantom.py. The main challenges in index order are high gain dispersion with overlap, high noise, maximum field overlap, temporal muscle interference, frequent contact failure, rapid gain change, weak suppression with poor contact, deep suppression with overlap, weak noisy responses, combined bursts and muscle, strong responses with noise and overlap, and combined movement and dropout. Several perturbations occur simultaneously in every regime.

## Upstream execution and implementation

The fixed prefix in model.py contains the two Gaussian classes from CBraMod/disentangle_v7/model.py. Private audit.py compares the source range against the pinned checkout after undoing the two added inputs and the single comment edit. The task supplies a deterministic deployment configuration. The integration point is the new observation method on the existing branch class. The verifier checks the prefix digest, loads that prefix independently, and accepts only an observation grid, subject prior and log precision from the worker. All scored posterior estimates come from the supplied four-pass recursion. A detached implementation cannot supply posterior targets. The model averages its group dimension, alternates gated predicted-counterpart subtraction with precision fusion, updates the content transition mixture and pools the subject state. The final scale is the inverse of the phantom's subject-dependent amplitude modulation.

A private forward-hook check (dev/trace.py, results/trace.log) records one call to each of the four layers and 16 transition selections in each dynamic layer for development cohort 0. Keeping exactly the same submitted observations while changing the removal logits from 6 to −20 raises suppression error from 0.08064 to 0.33867 and reconstruction error from 0.04740 to 0.32333. This ablation was performed in a separate diagnostic process.

The reference takes joint spectral measurements, detects unusable sensor windows out of band, and estimates reciprocal gains in the left null space of the mapped fields. It fits slow movement terms while compensating the sensor noise bias and iteratively reweighting residuals. Propagated noise affects the log-power observations and confidence. The response covariance couples bands, hemispheres and time. A robust rest estimate and its uncertainty enter the conditional response estimate, which in turn updates the subject prior. A small phase correction precedes the fixed deployment passes.

Initial stress runs exposed large between-seed variation in the error on suppressed coordinates. The final estimator uses paired permutations of the two bands' field indices and one-window shifts of calibration trials to stabilize that covariance. The earlier stress seeds 18436597 and 73192461 then became calibration checks. No query labels or regime IDs enter the estimator. The final independent seed was held out until the new estimator and ceilings were fixed.

## Controls and audit

* The untouched workspace produces zero observations. The standalone control installs the complete reference estimator as a separate module and leaves model.py untouched. Identical zero posterior scores verify the integration requirement.
* The static control screens flat and broadband faults and uses a regularized spatial inverse, noise correction, median resting profile and spectral precision. It assumes the nominal fields stay calibrated.
* The strong control performs 32 iterations of Huber-weighted alternating least squares with over-relaxation. It updates frequency coefficients and positive gains with sinusoidal drift, enforces the gain normalization, propagates inverse noise, and uses a mirrored calibration covariance, robust rest prior, correlated temporal posterior, subject update and phase correction. All four controls run through the same deployed model. The strong solver loses accuracy when estimating coupled subject and recording gain under overlapping fields.
* The contract specifies the patch and sample clocks, units, source order, initial state, no padding, offline access, all rest indices, strict mask, inclusive ceilings, dtype conversions and cohort weighting. There is no event matching or tie-breaking. The supplied smoke checks only shapes and finiteness. Both the starter and installed solution run it.
* The ARM64 image uses the authorized base and no additional packages. Harbor 0.28.0 parsed the configuration. Verification used direct ephemeral Docker runs without networking, two CPUs, two threads per specified library, 3 GiB memory and no GPU. No separate verifier environment is configured. CPU inference suffices for the adapter. The 600-second timeout is not an accuracy metric.

## Reproduction

Build environment/ with the specified Role A dev tag. From this private directory, run `./measure oracle_dev1 oracle_dev2 oracle_fresh1 oracle_fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The wrapper invokes solution/solve.sh or the corresponding control script inside a fresh container. Development uses seed 8192 and tests/test.sh. The independent pair uses dev/fresh.py to call the identical verifier with seed 39017869. Elapsed times include Python startup and the two processes. Memory is the full cgroup peak. See results/ for per-cohort numbers. Run audit.py and report.py with the host Harbor environment to reproduce the handoff and tables.

## Oracle calibration

Headroom is 100 × (ceiling − error) / ceiling. The worst value is the largest cohort error on that axis. Means give each cohort equal weight. Logs retain full precision.

| Lock | Axis | Ceiling | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | Suppression | 0.102 | 0.08328679 | 18.35% | 0.08200803 | 19.60% |
| mean | Subject | 0.0406 | 0.03319241 | 18.25% | 0.03289845 | 18.97% |
| mean | Change | 0.058 | 0.04718643 | 18.64% | 0.04726162 | 18.51% |
| mean | Lateralization | 0.1045 | 0.08559366 | 18.09% | 0.08436965 | 19.26% |
| mean | Reconstruction | 0.0585 | 0.04765719 | 18.53% | 0.04769718 | 18.47% |
| worst | Suppression | 0.1215 | 0.09710910 | 20.07% | 0.09477185 | 22.00% |
| worst | Subject | 0.05 | 0.04124780 | 17.50% | 0.03996491 | 20.07% |
| worst | Change | 0.0668 | 0.05357156 | 19.80% | 0.05371111 | 19.59% |
| worst | Lateralization | 0.121 | 0.09860746 | 18.51% | 0.09615126 | 20.54% |
| worst | Reconstruction | 0.0695 | 0.05654833 | 18.64% | 0.05623687 | 19.08% |

| Oracle run | Complete cohorts | Bounds | Wall s | Timeout factor | Peak MiB | Reward |
|---|---:|---|---:|---:|---:|---:|
| oracle_dev1 | 12/12 | pass | 21 | 28.6× | 1088.4 | 1.0 |
| oracle_dev2 | 12/12 | pass | 36 | 16.7× | 1088.8 | 1.0 |
| oracle_fresh1 | 12/12 | pass | 22 | 27.3× | 1088.2 | 1.0 |
| oracle_fresh2 | 12/12 | pass | 22 | 27.3× | 1090.4 | 1.0 |

Both repeats match every per-cohort floating result exactly. The largest absolute response, subject and reconstructed log amplitudes were 1.45778, 0.97558 and 1.88061 against guards of 4, 2 and 4. Shape, finite-value, range and deployment integrity checks passed on every cohort. Physical guards are hard validity conditions. The ten error ceilings determine continuous margins.

## Negative controls

| Control | Suppression | Subject | Change | Lateralization | Reconstruction | Pooled misses | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.59756213 | 0.32143137 | 0.13178754 | 0.26806600 | 0.36537755 | 5/5 | 12/12 | 0.0 |
| standalone_bypass | 0.59756213 | 0.32143137 | 0.13178754 | 0.26806600 | 0.36537755 | 5/5 | 12/12 | 0.0 |
| decoupled_or_static | 0.29465168 | 0.26753642 | 0.19689798 | 0.26641205 | 0.30713106 | 5/5 | 12/12 | 0.0 |
| strong_competent_baseline | 0.10358095 | 0.06185205 | 0.05275664 | 0.09273896 | 0.07354087 | 3/5 | 7/12 | 0.0 |

The strong control failed both subject and reconstruction ceilings in regimes 0, 2, 6, 7, 9, 10, 11. Cohort numbering starts at zero.

| Regime | Subject | Reconstruction |
|---:|---:|---:|
| 0 | 0.07502455 | 0.08344054 |
| 1 | 0.03459762 | 0.05247502 |
| 2 | 0.09917698 | 0.10833408 |
| 3 | 0.03192474 | 0.04298372 |
| 4 | 0.03553313 | 0.05065756 |
| 5 | 0.02807395 | 0.04053911 |
| 6 | 0.08327974 | 0.09287598 |
| 7 | 0.08232943 | 0.09272098 |
| 8 | 0.03495075 | 0.04977603 |
| 9 | 0.08177578 | 0.09119538 |
| 10 | 0.08366049 | 0.09475105 |
| 11 | 0.07189740 | 0.08274093 |
