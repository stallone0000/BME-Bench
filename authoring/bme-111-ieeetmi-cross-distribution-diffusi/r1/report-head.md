# Round 1 engineering verification

## Scope and changes

I read the previous B report before editing. The active task was identical to the archived Round 0 task apart from the archive's audit metadata. The new task keeps the editable CTReconstructor and Response integration, sparse fan geometry, prior model, weights, guidance, interpolant and four refinement calls per epoch. The real forward and adjoint probes still test the linear part with no mask on the inputs. See PROVENANCE.md for the pinned source and scale boundary.

Each examination now has a 40-view baseline and a 20, 22 or 24-view contrast acquisition of two registered sections. Alternating pulses illuminate a single panel with changing fluence and energy mixture. Two decaying states integrate transmission even through missing readouts. The post-log bias is fluence dependent. A signed shift changes the effective path before the spectral and memory nonlinearities. Image, change, calibration and projection errors now compete across both sections and epochs.

The trusted parent keeps the two true reservoirs and the two estimated reservoirs separate. The parent sends no follow-up payload until the baseline's final prior output and calibration have been committed and all eight probes have returned. It passes the committed prior output, submitted offsets and independently replayed detector state forward. The worker never receives true history, clean measurements, impulse flags, future data or regime names. The causal boundary is between complete rotations. Within a rotation the engine receives the current views together. The prior is mandatory on every call. The scoring process is separate from the editable engine.

## Regimes and scoring

There are three examination protocols per regime with N of 48, 48 and 56, and 73 or 85 bins. Tissue heterogeneity, cavities, bone, small inclusions, localized enhancement and washout, drift, impulse contamination, signed channel excursions and missing bins coexist. The four regimes emphasize spectrum changes, long persistence, view and block loss, and reversing drift. Fully missing views are encoder locked and still illuminate the detector. The private generator verifies ordinary-sample coverage and a conditional lower bound on same-pulse drift sensitivity. This bound holds with true image and incident state fixed. It does not imply joint identifiability on arbitrary anatomy.

The verifier records twelve full-exam probe checks, 20 regime maxima, five pooled checks and one execution check. Every regime maximum is taken over three full examinations. All 38 checks are mandatory. The error units, equations, causal order, support, lock and timing rules appear in environment/CONTRACT.md. The public smoke fixture only checks one stage's shapes and finiteness. The test runner initializes zero reward, hashes trusted runtime files, copies ordinary modules to a clean directory and runs the engine as UID 65534 with a restricted environment. It samples summed RSS approximately every 100 ms, which can double count shared pages or miss short peaks.

## Solution and counterexamples

The solution assembles the lower triangular dependence in exposure order and indexes it in slice order. Transmission derivatives and a transposed persistence matrix propagate residuals into the linear detector adjoint, drift and channel offset gradients. CG initializes the baseline. The solution fits latent sections and calibration jointly, with robust fidelity, a sharpening spatial and inter-section penalty, a localized temporal penalty and a shared offset estimate. It uses previous prior displacements in the final update. All parameters come from the public interface and fixed solver settings. No verifier code, seed, family key, phantom or target is read.

* r0_winner is the recovered final submission. The original detector and reconstructed final engine match the recorded byte lengths. Replaying them on Round 0 reproduced all 19 passing cases, all twelve metric vectors and every probe exactly. See a-controls/r0_winner/README.md and r1/verify_replay.py. The same modules run unchanged through both epochs of Round 1.
* strong_competent_baseline uses the full nonlinear forward model, exact reverse derivative, prior feedback, robust outlier treatment, temporal coupling and offset sharing. It uses smooth convex spatial and section TV with progressively narrower transition widths and a larger optimization budget. This control tests whether a competent physical model and standard TV suffice.
* decoupled_or_static keeps the nonlinear detector and its actual incoming memory, the prior and the full baseline optimization budget in both epochs. It reconstructs the two epochs separately, with no temporal image penalty or transferred channel estimate.
* standalone_bypass runs an offline damped sparse least-squares reconstruction on the available fixture and saves its output. The application collects only the two editable modules. The additional lsqr_adapter wraps the same standalone inversion for every actual examination with correct linear operators. This separates the effect of the interface from numerical quality.
* nop leaves the starter untouched.

## Docker results

