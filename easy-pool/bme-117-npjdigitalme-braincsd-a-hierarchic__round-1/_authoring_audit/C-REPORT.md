# Role C independent audit · Round 2

**ready_for_luna · 96/100 · zero actionable defects**

Task `bme-117-npjdigitalme-braincsd-a-hierarchic`. Reviewed the current public files and solution against the Round 2 handoff hashes and all seven current verifier files against Role B’s freeze. All matched their respective manifests. The test entries in the earlier author manifest describe the superseded preblind suite.

## 1. Paper and official implementation — 20/20

- The seed records 2026 and DOI 10.1038/s41746-026-03237-6. Both local full-text links resolve. The PDF parses as 10 pages and the text contains 51,859 characters. The local version is the 7 November 2025 preprint, arXiv 2511.05630v1. Its equation numbering is the one used in PROVENANCE.md.
- The [journal’s code availability statement](https://www.nature.com/articles/s41746-026-03237-6_reference.pdf#page=30) identifies the same GitHub project as the seed and local origin. The clean checkout matches `1f42c85d8d8dc5ad2263b9036b2f60063d1b4515` exactly.
- The provenance map connects III-A to the six atlas banks in foundation_f.py, III-B (9–12) to time/check routing and Pearson FC in Connect_gen.py, and III-C (13–14) to refinement in Connect_gen_f.py under Network/FC_SC_gen/models. Verified all six gate widths and Python AST equality of both deployed expert forward methods with upstream.

## 2. Biomedical execution and resources — 19/20

- Every scored scan passes three echoes through the locked temporal and navigator experts, then the network gain bank. The scorer compares the calibrated masked signal to the simulated readout before forwarding it to the model. The wrapper executes extraction, two temporal correlation calls and refinement. An external archive receives no credit.
- This is a calibrated fMRI phantom with fractional transit, partial volume, packet motion, spin history, censoring and cohort inference. The oracle jointly estimates latent responses and motion with robust iterative updates and infers covariance patterns. The scope is synthetic signal recovery, with no patient validation or trained checkpoint reproduction. The contract supplies forward physics and scoring definitions while leaving the inverse method open.
- Docker inspection confirmed arm64 and inherited root on bmebench-base-neuro-signal:arm64. Two CPUs, zero GPUs, internet disabled, no GPU compose required. Fixed seeds, single-thread math settings and exact replay support determinism. Harbor allocates 4096 MB. The stricter published 3 GiB evaluation limit is enforced by sampled anonymous plus shared memory every 0.2 s with RSS fallback. The excess-memory control failed. Oracle peak was 994,238,464 bytes in 29.66 s of 570 s allowed, with 600 s outer timeout. No speed ranking or microbenchmark.

## 3. Anonymity and solution integrity — 15/15

Scanned instruction.md and all environment files for titles, names, venue, identifiers and repository links. No matches. No task-root README exists. No listed user, host, group, internal path or mirror string appeared anywhere in the task. task.toml names BME-Bench and has no verifier environment table. solve.sh copies only the two repair modules. Neither uses test files, hidden draws or stored answers.

## 4. Native receipts and resistance to shortcuts — 20/20

Inspected both active jobs under synth/b-verify-jobs using the task ID and agent suffix. Both lock files specify Harbor 0.28.0. Both trial result files have null exception_info and valid rewards matching verifier/reward.txt. Both verifier/results.json files match B’s retained copies byte for byte. No Harbor rerun.

| Agent | Trial suffix | Reward | Checks |
|---|---|---:|---|
| Oracle | JsA4UvR | 1.0 | 106/106 passed, including 24 scans, 3 integration checks, 78 numerical limits and resources |
| Nop | oKQsfKJ | 0.0 | 2 passed, 1 failed. Legacy coff calls mask.view on a dictionary on scan zero |

Nop stops before numerical scoring, as expected from the worker traceback. The oracle and completed controls establish full suite coverage.

Checked b-controls/r2 logs. Standalone bypass scored 0.0. Static missed all 78 limits. The competent nine-delay, twelve-iteration robust parcel and motion solver scored 0.0 with 57 misses, including 3–5 per regime across all twelve and five pooled. The Round 1 frozen oracle modules match both prior hashes and missed nine limits for 0.0. Round 1 ended in repair. The archived Round 0 winner scored 0.0 on timeout after 11 scans. Its first pair already misses all six R01 bounds, including retained RMS 0.37002 versus 0.11449. Failure is independent of timing.

## 5. Fairness and ground truth — 22/25

Compared the public interface, units, ordering, shapes, masking, immutable inputs, wrapper calls, replay, hard invariants and resource limits with invoke.py, phantom.py, evaluate.py and supervise.py. All 78 thresholds match the contract in order. Independently reduced the 24 recorded oracle error vectors to 12 pair RMS rows and pooled RMS. All 78 values agree within 1e-14. Minimum headroom was **17.4545%** using 100 × (1 − error / ceiling), R07 Censored 0.1592385778 against 0.19291.

Three direct checks against the contract follow.

1. Readout order clamps delayed time before applying the next-sample slice interpolation. Packet history advances on every frame before masking. Repeated source indices contribute separately.
2. Cohort truth excludes the subject, centers each of 24 repeats independently over each reporting range, then stacks and normalizes columns before the Gram product. The five windows have 40 samples each.
3. Change uses consecutive differences of the five window errors only, with normalized membership on both sides and all 144 entries included. Run, Windows and Cohort instead select strict upper triangles. Response projection and lower-triangle PSD checks use the public 1e-7 tolerances.

The score reserves four points for evidence limits inherent in a synthetic phantom and finite hidden draws. All mandatory gates pass.
