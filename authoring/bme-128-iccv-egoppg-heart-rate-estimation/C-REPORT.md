# Role C independent audit

**ready_for_luna · 96/100 · zero defects**  
Task `bme-128-iccv-egoppg-heart-rate-estimation` · 2026-12-30

## Grounding and execution

1. **Paper and repository pass.** All three cache links resolve. The 2025 seed matches the title and authors of the 16-page PDF parsed by pdfinfo, the 68,242-character text and the ICCV 2025 upstream README. The clean checkout has origin `https://github.com/eth-siplab/egoppg` and HEAD `5bb8437a13bfa4ee8ced89126dec66db4c40f4c0`, exactly as pinned.
2. **Critical path passes.** I checked PROVENANCE.md against the paper and source. Section 5.1 equations 1–2 inform the new synthetic reflectance and illumination model. Section 5.2 maps to `preprocessing/preprocessing_helper.py` frame standardization and `ml/models/PulseFormer.py` IMU cross-attention and spatial gating in equations 3–4. The digest-checked sensor computes all differences, including the repaired last interval, and feeds them through the adapted attention forward pass and ChannelPool, BasicConv and SpatialAttentionGate. Both gains weight the delivered frames. The oracle reverses the gains for optical calibration and reuses temporal quality in regression. Sections 5.3 and 7.1 map to integration, detrending, polarity reversal and filtering adapted from `evaluation/post_process.py`. The paper supplies the 0.5 Hz lower edge.
3. **Biomedical workload passes.** The verifier renders synchronized binocular 12-bit exposures and three-axis acceleration, then requires signed pulse reconstruction and local rate tracking through motion, glare and cadence crossings. Fixed projections replace training. The solver estimates illumination, robustly pools tissue, separates delayed motion and harmonics, and tracks phase. Only the two modules are copied by solve.sh. Neither reads tests or hidden data. The internal worker pipes transport numerical arrays. Scoring depends on waveform and physiological errors over 96 captures. The contract supplies no closed-form reconstruction recipe or self-certifying objective.
4. **Runtime passes.** Docker inspection confirms arm64 and default root for the authorized `bmebench-base-neuro-signal:arm64`. CPU only, two cores, zero GPUs, no GPU compose required. The build copies local files only. Seeded captures, fixed coefficients, single-thread settings and exact replays support deterministic offline evaluation. The container allocation is 4096 MiB. The separate 3 GiB pipeline guard samples anonymous and shared memory every 50 ms. Oracle peak was 579,063,808 bytes with zero VRAM. Sampling cannot exclude subinterval spikes. The 540 s guard within 600 s is a timeout only.

## Anonymity and integrity

All eight public SHA-256 digests match PUBLIC-HANDOFF.md. All four tests match b-controls/independent/frozen.sha256. I reviewed instruction.md and the six environment files. There is no root README. No identifying title, author, paper or venue identifiers, project links, or repository URLs appeared. The entire task tree was clean for the requested account, host, group, internal path and mirror strings. The metadata author is BME-Bench and there is no verifier.environment table.

## Native receipts and controls

I inspected both jobs under `synth/b-verify-jobs/` with the task ID and suffixes below. Both lock files identify Harbor 0.28.0. Each job has zero errored trials. Both trial result files have null exception_info and valid rewards matching reward.txt. Both verifier results match the independent saved copies. No Harbor rerun was needed.

| Job | Trial suffix | Reward | Evidence |
|---|---|---:|---|
| -oracle | 2L3MQep | 1.0 | 167/167 in 26.366 grader seconds, including 3 file checks, 96 captures, 2 repeats, 65 ceilings and memory |
| -nop | x3bbp6U | 0.0 | 1/3 file checks passed. Both unchanged submission files failed. The sensor passed. |

Nop intentionally returns before capture generation in grade.py. Its empty families object is consistent with this branch. Full numerical coverage is present for the oracle and the following controls. I checked the independent JSON and reward files against B-REPORT.md.

| Control | Reward | Failed ceilings | Regimes with failures |
|---|---:|---:|---:|
| Standalone 75 bpm bypass | 0.0 | 65 | 12 |
| Strong classical estimator | 0.0 | 59 | 12 |
| Archived previous winner | 0.0 | 63 | 12 |
| Sparse delay estimator | 0.0 | 2 | 1 plus pooled |

The strong implementation uses trim normalization, Huber pooling, delayed nonlinear inertial regression with drift and Hilbert demodulation. Its failures are accuracy failures. Both archived files match the prior b-controls/strong directory byte for byte, where the original reward was 1.0.

## Fairness and ground truth

The public interface specifies the two changed regular files, immutable sensor, worker separation, stdout restriction, units, axes, optical sign, gains, padding, shapes, finite floating outputs, terminal zero, positive cropped deviation, rate bounds and exact repeats. The verifier implements these checks. Each family has four captures per frequency. Three detailed checks follow.

1. **Timing and sign.** Integration starts at zero and uses increments through N−2. Detrending, reversal and fourth-order forward-backward filtering precede the [3,57) crop. The reference uses full-record SOS filtering. Burst uses 18 three-second RMS values and linear percentile index 15.3.
2. **Motion.** The verifier filters each full IMU axis, rolls before cropping, then standardizes per axis with population deviation. Inclusive shifts are −2 through 2 at 10 Hz and −6 through 6 at 30 Hz. The maximum absolute dot product divided by crop length matches the specified mean product.
3. **Rates and aggregation.** Centers 4 through 56 step by two seconds. Reference means use half-open four-second windows. Change averages the 26 absolute differences of rate errors. Exact repeats effort/1 and drift/6 have no scoring weight. All ceilings are inclusive.

I recomputed the 60 regime and five pooled means from the oracle capture errors. All agree to floating-point precision.

| Metric | Pooled / ceiling | Worst regime mean / ceiling |
|---|---|---|
| Wave | 0.057790 / 0.08 | quadratic 0.086037 / 0.111 |
| Burst | 0.073710 / 0.1 | quadratic 0.112420 / 0.146 |
| Motion | 0.012568 / 0.01615 | lag 0.021205 / 0.025 |
| Rate | 0.083129 / 0.114 | quadratic 0.130505 / 0.19 |
| Change | 0.117622 / 0.164 | quadratic 0.182541 / 0.274 |

Minimum unrounded headroom is 15.1817% for lag Motion. The score reflects the narrow reserve there and the limits of sampled memory evidence. All gates pass.
