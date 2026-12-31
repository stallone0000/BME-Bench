# ECG to gated short-axis motion

## Site and target

You receive an offline batch from one site at a time. The first N subjects have paired imaging measurements. The next Q subjects are ECG queries in the requested output order. Each scored batch has N = Q = 512. A subject occurs once. There are 12 independent batches. No correspondence exists between row numbers across banks or sites. You may use the complete current batch, including all unlabeled waveforms, with no causal restriction. Do not retain state between sites.

These are analytic cardiac phantoms. Mechanical and electrical phenotypes share latent variation with independent scatter. Electrical activation morphology covaries with chamber size. Recovery timing and the spatial pattern of repolarization carry information about the timing, extent and regional asymmetry of contraction. These associations apply to the simulator. They imply no clinical calibration. The bank samples the local acquisition distribution. The query population may have a different phenotype distribution. Expect variation in heart rate, rhythm, lead sensitivity, orientation, interference, baseline and contact quality. Some beats may be aberrant. The target is a single underlying representative mechanical cycle, independent of transient recording artifacts. There are no quality flags or query cine inputs.

## Interfaces

Complete both methods below. You may add imports and helpers within the same two Python files. Keep the class names, no-argument constructors, other methods and public signatures. Only those two ordinary files, at most 262144 bytes each, are copied to the inference directory. Other workspace files are fixed. The verifier checks the hashes of `gating.py` and `objectives.py`. No additional scripts, data, downloads, external services, GPU, test access or nonstandard paths are available to your algorithm. Use only the supplied tensors and installed libraries. No file I/O, child processes, grading modifications or monkey patches. No output to stdout. Use deterministic computation and seed any random choices.

1. `form_ed_ed_patches.py` defines `ECGHeartBeatRepresentation.forward(self, heartbeats_tensor, rr)`. Build a representation for all N+Q subjects. Its internal type and dimensions are yours to choose.
2. `EmbeddingsReduction.py` defines `EmbeddingsReduction.project(self, local, target)`. The first argument after self is exactly the previous return value. The second is the paired reference tensor in calibration order. Return one finite CPU torch.float32 or torch.float64 tensor of shape [Q,13,8] in millimetres.

Scoring calls those two stages directly on fresh instances under torch.no_grad(), with deterministic Torch algorithms enabled. The normal module forward path in the starter exposes the same data. Spatial pooling in `_transform_mri_embeddings` averages eight location tokens per frame. Each token contains eight times its sector radius at its own coordinate and zero elsewhere. Thus `target` is float32 [N,13,8] of actual radii. The smoke batch is smaller and arbitrary, for shape and import testing only. No accuracy is required on smoke.

## Samples and coordinates

* `heartbeats_tensor` is CPU float32 [N+Q,5,160,12] in mV, ordered by subject, chronological complete R-to-R interval, resampled position and lead. Lead order is I, II, III, aVR, aVL, aVF, V1 through V6. `rr` is CPU int64 [N+Q,5] of original interval lengths in samples at 250 Hz. Each length L is in [145,300]. No padding or missing values. A poor lead can still contain finite samples.
* Gates are given. Each interval contains both R endpoints in the raw recording, hence L+1 raw samples. Adjacent intervals share the boundary sample. The fixed input operator linearly interpolates the raw interval at zero-based positions (j+0.5)(L+1)/160 − 0.5 for j = 0,…,159, clipped to [0,L] with constant endpoint extension. An integer position uses that sample. The raw time origin is the left gate and the unit is 4 ms. There is no gate search, gap or wrap from the final beat to the first.
* Each cine is a midventricular short-axis endocardial boundary represented by eight radii about the moving cavity centre. Sector s = 0,…,7 points at angle sπ/4, starting at the positive horizontal axis in the anatomically standardized plane, counterclockwise with positive vertical up. Sector identity is fixed across subjects and phases. Radius values represent sectors of equal angular width.
* Frame k = 0,…,12 is at k/13 of the representative cycle. Frame zero is end diastole at the R gate, frame 13 is frame zero and is omitted. There is no per-query clock shift, sector rotation, reflection or retrospective alignment in grading. All indices below are zero based. Phase and sector differences wrap modulo 13 and 8 respectively. The smallest index wins any tie for a minimum. Scores use the minimum value itself.

## Physical and execution requirements

Every predicted radius must lie in [4,40] mm and may never exceed that subject's frame-zero radius in its sector. Adjacent phases in a sector and adjacent sectors at a phase must differ by at most 10 mm in absolute value, including wrap. These are synthetic geometric bounds. A violation anywhere fails the run. Inputs are scored on CPU with two cores. Keep total memory including grading within 3 GiB. The inner verification process has 575 s for the complete suite within a 600 s outer limit. Errors, invalid returns or timeouts fail.

## Scoring

Compute each descriptor independently on estimates and on hidden reference radii R. All means weight their entries equally. Use float64 for grading. For each subject let

* E[s] = R[0,s], A[k] = π mean_s R[k,s]² and F = 100(1 − min_k A[k]/A[0]).
* D[k,s] = E[s] − R[k,s], m[k] = mean_s D[k,s], H[k,s] = D[k,s] − m[k].
* V[k,s] = R[(k+1) mod 13,s] − R[k,s], v[k] = mean_s V[k,s]. These are frame increments without time scaling.

Within each batch the first four errors are the mean absolute difference of E, mean absolute difference of F, square root of the mean squared difference of H, and mean absolute difference of V. Reduce over all query subjects and all indicated entries, including frame zero.

The two cross-modal losses compare the following concatenated features derived from the predicted and paired reference fields. Vector blocks use increasing sector order.

* One vector per subject contains (mean_s E[s] − 24)/3, (F − 52)/10, (m[4] − m[7] − 0.9)/2, the eight mean_k H[k,s]/0.65 and a final constant 2.
* One vector per phase contains (m[k] − 3)/4, v[k]/2, the eight H[k,s]/3 and a final constant 1.

For two ordered lists X (predicted) and Y (reference) of equal length M, let S[i,j] be their Euclidean cosine similarity divided by temperature. The loss in nats is

    (sum_i logsumexp_j S[i,j] + sum_j logsumexp_i S[i,j]
      − 2 sum_i S[i,i]) / (2 M).

Use natural logs and all entries including the diagonal. Equal scores receive equal softmax mass. Patient loss uses one list pair of length Q at temperature 0.04. Phase loss averages the separate length-13 losses for each query at temperature 0.025. Only the same index is positive in either direction. The fixed loss modules implement these comparisons.

## Binary decision

For each column of errors take the arithmetic mean of the 12 batch scores and separately their maximum. The regional square root occurs before pooling. All twelve upper bounds are inclusive with no rounding or extra tolerance.

| Error | Mean | Maximum |
|---|---:|---:|
| End-diastolic radius (mm) | 0.60 | 0.66 |
| Fractional area change (percentage points) | 2.09 | 2.54 |
| Regional displacement (mm) | 0.208 | 0.253 |
| Radial increment (mm/frame) | 0.091 | 0.106 |
| Patient loss (nats) | 2.66 | 3.22 |
| Phase loss (nats) | 0.54 | 0.612 |

Reward is 1.0 exactly when every requirement and bound passes, otherwise 0.0.
