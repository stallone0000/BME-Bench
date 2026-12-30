# Role C independent audit · Round 1

**ready_for_luna · 100/100 · zero defects**  
Task `bme-104-ieeetmi-landmark-free-preoperative` · 2026-12-30

## 1. Paper and source integration · 20/20

- The seed records 2025. The three local links resolve. pdfinfo parsed 13 pages, and paper.txt contains 71,172 characters. The April 2025 manuscript and official checkout README agree on the title, authors and arXiv 2504.15152. The README links the IEEE publication. The seed has no DOI.
- The clean checkout has origin `https://github.com/junzastar/self-p2ir` and HEAD `60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079`, matching the seed. I ran extract.py in a temporary tree and reproduced the deployed operators.py byte for byte.
- PROVENANCE.md ties IV-C (1–2) to lib/geometry.py, IV-D.1 (7–9) to models/lepard/{matching,procrustes}.py and IV-D.2 (10–12) to models/{NDP_base,rigid_body}.py. The fixed engine prepares depth and dual-softmax scores, fits the weighted proper rotation and applies the Euler correction and gated pyramid in replay. The verifier checks the adapter and operator digests. Replacing the adapter failed before execution.
- The task uses synthetic surfaces, simulated descriptor observations and reduced displacement fields. The temporal load law is a benchmark extension. This audit covers registration operators and phantom evaluation, with no claim of clinical validation or replication of training.

## 2. Anonymity and packaging · 20/20

- Reviewed instruction.md and the entire environment including source comments and smoke fixture. No task-root README exists. No paper title, author, venue, publication ID, repository URL or named method identifier was disclosed. The whole task tree was clean for all listed accounts, hostname, group, internal path and mirrors.
- task.toml names BME-Bench and has no verifier environment table. All ten public handoff hashes, four solution hashes from A's Round 1 manifest and four current verifier hashes from B's blind freeze matched. Only public files enter the image.

## 3. Engineering and resources · 20/20

- Docker inspection confirmed the authorized bmebench-base-imaging-gpu:arm64 image is ARM64 with default root. The Dockerfile inherits that user. The estimator runs separately as UID 65534. This is a CPU workload with two cores, zero allocated GPUs and internet disabled. GPU Compose is inapplicable.
- Seeded acquisitions, seeded reference sampling and single-thread numerical settings support repeatability. The 4096 MiB container allocation includes overhead. The separate 3 GiB working limit counts anonymous, shared and kernel memory at roughly 40 ms intervals and after replay. Native oracle peak was 851,398,656 bytes with zero VRAM. Worker time was 33.0 s against 480 s inside a 600 s verifier budget. Timing earns no points.
- solve.sh installs two implementations and fit.py. The solution uses measured inputs, robust pose estimation, surface intersection, sensor correction and load history. I found no test access or stored answers. Each acquisition requires a numeric commitment before the next. Independent replay scores hidden anatomy, including occluded tissue. Unknown correspondences, projection, pose and history prevent simple exact-output or convex certification shortcuts. The contract specifies forward physics and evaluation while leaving inverse estimation open.

## 4. Contract and ground truth · 20/20

Checked staging, method calls, frame immutability, shapes, finite ranges, support and conditioning, camera axes, units, motion order, geometry barriers and six errors against the public instructions and contract. Recomputed all 150 means from the 90 native oracle score vectors and compared each decision with the public table. All matched within 1e-12. Minimum headroom was **19.38%** for pooled calibrated lift at 0.066109197 mm against 0.082 mm, using 1 minus score divided by ceiling.

Three detailed checks follow.

1. **Signed volume.** In tests/views.py geometry, the face cross product dotted with the first vertex minus the vertex mean equals the specified centered determinant by multilinearity. The signed quotient preserves the inclusive 0.32 and 2.1 bounds even with inconsistent winding.
2. **Lift.** render divides projected weights by vertex depth and normalizes by reciprocal summed weight. errors uses these same full clean first hits for both meshes, scaling the reference by submitted over true scale. Masking and dropout apply only to observations.
3. **Increment.** tests/grade.py reconstructs object coordinates using the entering submitted memory before commit. views.py centers prediction and truth separately and differences successive errors. The previous error resets to zero for each patient. The truth generator advances its own memory independently.

## 5. Native receipts and controls · 20/20

Inspected both task jobs in synth/b-verify-jobs directly. Both lock files specify Harbor 0.28.0. Both trial result files have null exception_info and valid rewards matching verifier/reward.txt. Both verifier/results.json files match B's saved copies. No Harbor rerun was needed.

| Agent | Trial suffix | Reward | Passed / total | Frames scored | Means evaluated |
|---|---|---:|---:|---:|---:|
| Oracle | Vj4nBWY | 1.0 | 242 / 242 | 90 | 150 |
| Nop | 2RzPubY | 0.0 | 1 / 242 | 0 | 0 |

The oracle completed all six regimes and 18 sequences. Nop passed fixed-source validation and exited without a complete first reply at the unimplemented interface. The verifier recorded every unreached check as failed. This expected early exit provides negative-control evidence. Full execution is demonstrated by the oracle and both substantive controls.

I reviewed b-controls/r1-blind scripts, logs and case data and recomputed the 150 means for each substantive control. Standalone bypass scored 0.0 with changed engine.py. The strong baseline combines robust matching, descriptor unmixing, reweighted nonlinear fitting and compliance estimation. It scored 0.0 with 185/242 passes. Regime-level misses were 3, 3, 3, 3, 3 and 2 in roll, range, instrument, clipping, reversal and combined order. The archived Round 0 winner scored 0.0 with 117/242 passes and five missed means per regime. Both completed all 90 frames, so their failures demonstrate accuracy limits independent of execution failures.
