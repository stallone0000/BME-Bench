# Role C independent audit · Round 1

**ready_for_luna · 100/100 · zero defects**  
Task `bme-120-ieeejbhi-codephys-robust-video-bas` · 2026-12-30

## 1. Paper and source integration — 20/20

- The seed and pinned repository citation agree on the 2025 IEEE JBHI paper CodePhys, DOI 10.1109/JBHI.2025.3540134. The local links resolve. pdfinfo parsed 14 pages, and the matching manuscript text contains 78,363 characters.
- The clean checkout has origin https://github.com/xjtucsy/codephys and HEAD `2a2e5cb09f864aed2c0345a438bd989ca146e3af`, exactly matching the seed. Its README identifies the paper and links the journal record.
- Checked the PROVENANCE.md mapping of III.A (1)–(6) and III.B (11) to archs/code_rppgnet.py and III.B (7) to archs/physnet_divided.py. EmbedLayer, Encoder and Decoder match by Python AST. The squared-distance lookup, first minimum, hard substitution and decoding survive in PulseCodec.synthesize. The spatial gate retains mean/max pooling, convolution and sigmoid with a calibrated single plane.
- The independent parent recomputes the map and runs the calibrated codec on both the submitted and clean drives. Each block makes 75 selections from 64 learned 16-dimensional rows. Decoding affects waveform, slope, rate and field scoring. Calibration and pressure physics are benchmark adaptations.

## 2. Anonymity and integrity — 20/20

- Reviewed instruction.md and the complete environment. No task-root README exists. Case-insensitive scans including binary calibration found none of the listed personal, machine, group, shared-path or mirror strings anywhere in the task. No public paper title, author credits, venue, DOI, preprint ID or repository URL appeared.
- task.toml names BME-Bench and has no verifier.environment table. All nine public handoff hashes and nine frozen verifier hashes match. All four protected fixtures match the public originals byte for byte.

## 3. Biomedical workload and execution — 20/20

- The system estimates pulsatile absorption from registered RGB video under pressure, spatial mixing, lag, drift, reflections and frame loss. Three irrevocable reports constrain a single 900-frame field. The binary pipe delivers only the current block. The inverse problem requires spatial and temporal estimation with a discrete learned readout. The public equations specify the forward model and scoring while leaving the estimator open.
- solve.sh installs reconstruction.py and patches the two allowed regions. The implementation fits camera and tissue response and searches the public codec using observed signals. No hidden reads, keyed answers or test access found.
- Docker inspection confirmed arm64 and inherited root for bmebench-base-neuro-signal:arm64. This CPU derivative uses zero GPUs and needs no GPU compose file. Internet is disabled. Fixed seeds, single-thread numerical defaults and frozen weights support deterministic replay.
- The container allocation is 4096 MiB. The verifier separately enforces 3 GiB aggregate RSS at 50 ms intervals. Oracle peak was 1,181,351,936 bytes with zero VRAM. Its 34.89 s worker interval leaves ample room under 500 s. The 580 s wrapper and 600 s verifier budget impose no speed ranking.

## 4. Contract and discrimination — 20/20

Checked the file and array rules, telemetry, coordinates, units, state transitions, bounds, normalization, all six errors, both ceiling rows and resource limits against the public contract. Three independent checks ran offline in the base image without invoking Harbor.

1. Recomputed tissue density for all 108 blocks with an equivalent exponential update. Carrying compression across blocks, resetting drive retention, and updating before sampling agreed within 1e-10 at every tissue sample, including missing times. Reference densities were zero. The grader scales refill error by the true gain span divided by 12.
2. Independently windowed all clean drives and used full complex FFTs. All 756 winning bins agreed with metrics.rate over inclusive bins 400–1800. The common bin offset cancels in differences, and division by ten gives bpm.
3. Explicitly enumerated six run and three position means per regime on a seeded error tensor. The worst weighted subgroup per axis matched reduce_errors in all six regimes. Pooled means weight all 108 blocks equally. The smallest of 42 oracle margins was 18.0553% for pooled waveform, 0.10652815 against 0.130.

Reviewed B-REPORT.md and b-controls/r1 source and results. The standalone replacement failed protected bench.py integrity for 0.0. The strong control combined optical inversion, robust pressure fitting and 128 codec candidates. It passed 33/46 and scored 0.0, failing code error in all six regimes and rate in five. The archived Round 0 winner files match the replay implementation and scored 0.0 on physical bounds.

## 5. Native receipts — 20/20

Inspected the saved Docker jobs under synth/b-verify-jobs with task suffixes -oracle and -nop. The installed Harbor distribution is 0.28.0, consistent with Role B's record. Both trial locks identify the same task digest `sha256:97696bcd03d1990bccbcf5a5f89a3254d5a14f94432b0e9d64e6759fcac401c3`. Each job completed one trial with zero errors. Trial result.json rewards match verifier/reward.txt. Both verifier/results.json files confirm 108 causal readouts and all 42 numerical checks.

| Trial | Reward | exception_info | Pass | Fail | Peak RSS bytes |
|---|---:|---|---:|---:|---:|
| oracle · XUiBq78 | 1.0 | null | 46 | 0 | 1,181,351,936 |
| nop · dGychwx | 0.0 | null | 4 | 42 | 1,090,998,272 |

The receipts are consistent. No Harbor rerun was performed.
