# Role C independent audit

**ready_for_luna · 96/100 · zero blocking or scoring defects**

Task `bme-117-npjdigitalme-braincsd-a-hierarchic`. I reviewed the frozen task and existing native trials. I ran no Harbor jobs. All nine public handoff hashes and five frozen test hashes matched.

## 1. Grounding and source identity — 24/25

- The seed records 2026. The resolved local full text is the 7 November 2025 preprint, 51,859 characters. pdfinfo parsed its 10-page, 4,846,863-byte PDF 1.7 with matching title and authors. Both versions are in scope.
- The [journal code availability statement](https://www.nature.com/articles/s41746-026-03237-6_reference.pdf#page=30) identifies SXR3015/BrainCSD. The local Git origin matches case-insensitively. The clean checkout HEAD matches seed SHA `1f42c85d8d8dc5ad2263b9036b2f60063d1b4515`.
- PROVENANCE maps III-A through III-D and IV-B to concrete classes and routines. III-B (9–12) connects temporal routing and Pearson FC to Network/FC_SC_gen/models/Connect_gen.py. III-C (13–14) connects network routing and individual/group refinement to Connect_gen_f.py. I compared both MoELayer_time.forward and MoELayer.forward by Python AST against those files. Both matched.
- Scope clarification for the private provenance table's phrase “retains these memberships” — the phantom preserves six network categories and 160 parcels. Its permuted modulo-six IDs give 26–27 parcels per network, distinct from the original unequal atlas bank sizes. The public contract and scorer both use the supplied IDs. This does not change any required inference or score.

## 2. Biomedical computation and runtime — 23/25

- The worker routes raw echoes through the locked temporal, polarity and spatial experts to estimate echo slope, remove navigator signal and undo network gain. The scorer checks the recovered masked observation against the independently generated signal. The model only receives the resulting measurement and metadata. This is substantive upstream inference with calibrated weights.
- The oracle models fractional timing, sparse motion mixing, nuisance signals, variable noise and missing observations. It estimates block covariances and uses robust iterative reconstruction before computing temporal FC and separate subject and cohort estimates. solve.sh copies only the two model modules. Neither module reads tests or reference data.
- Docker image inspection confirmed arm64 and inherited root for bmebench-base-neuro-signal:arm64. CPU only, no compose override needed. Internet disabled, no downloads, fixed scan seeds, single-thread numerical libraries and exact replay of scan zero. The 570 s evaluation guard sits inside 600 s. No timing score.
- The 3 GiB workload budget is supported by A's two offline oracle logs at 885,587,968 and 883,720,192 peak bytes and zero GPU use. Harbor allocates 4096 MiB. The final verifier samples anonymous and shared memory every 0.2 s against 3 GiB. This permits brief unobserved peaks. The final receipts do not record a continuous high-water mark.

## 3. Anonymity — 15/15

I reviewed instruction.md and environment files. No root README exists. No title, author, venue, publication identifier or repository URL surfaced. The task-wide scan found none of the listed accounts, host, group, shared path or mirror strings. task.toml names BME-Bench and has no verifier.environment table.

## 4. Fairness and independent checks — 20/20

The public model specifies percentage points at 30 ms, TR 1 s, zero-based indexing, source offsets with final-frame clamping, additive repeated contributions, observed-row masks, nuisance and noise conventions. The immutable wrapper supplies the call sequence. Shapes, float64, finite values, read-only inputs, deterministic independence, amplitude and matrix checks, all six error definitions and resource guards are public. The calibration comparison checks fixed code. It imposes no additional solver tolerance.

1. In phantom.generate and grade.corr, clean[0] is the subject. Each of 24 repeats is centered within its own range along time before flattening and normalizing. This matches the pooled cohort target for the run and five 40-frame windows.
2. In grade.score, Change differences only the five window errors. Column-normalized membership maps give four 6 by 6 matrices including diagonal pairs. Other FC edge errors use strict upper triangles. The two reconstruction errors use complementary acquisition masks.
3. Preliminary Pearson checks reject constant columns per range. Subject and cohort checks use lower-triangle eigvalsh with minimum −1e-7, unit diagonal and symmetry within 1e-7 and magnitude at most 1+1e-7. The series cap is inclusive at 10.

All 78 receipt limits equal the published values. I recomputed the paired and pooled RMS from all 24 oracle error vectors. Maximum absolute discrepancy was 1.39e-17. Minimum headroom measured as 100 × (1 − error/limit) was **17.377%** on R11 Censored, above 15%.

## 5. Native receipts and controls — 14/15

Both job locks under synth/b-verify-jobs with the task ID and agent suffix record Harbor 0.28.0. Both trial locks share task digest `sha256:0966acf448fcbffa6f9e6166b24636c2ed336eebd58ef7824916813e527d82d6`. Each job has zero errored trials. Trial result rewards agree with verifier/reward.txt.

| Trial suffix | Reward | exception_info | Passed / total | Execution evidence |
|---|---:|---|---:|---|
| oracle STVHMt5 | 1.0 | null | 102/102 | 24 measured scans, successful replay, 72 regime and 6 pooled comparisons |
| nop xLiQXwt | 0.0 | null | 0/102 | All cases registered. Legacy mask.view on a dict failed on scan zero. No numerical results reached. |

The nop result is an expected early failure. Only the oracle demonstrates full execution. The verifier initializes unreached cases as failures. The receipts agree with B's account.

I inspected b-controls source, logs and results. Standalone replacement failed the locked acquisition digest at 0.0. Static regression passed 24 checks and failed 78. The strong baseline jointly models delays, mixing and nuisance with robust weighted ridge, preconditioned CG, Gaussian block selection and cohort shrinkage. It passed 53 checks including all 24 scan checks and failed 49, including censored reconstruction in all 12 regimes. Both scored 0.0. No previous round was identified.

The public smoke case gives no hidden targets or solver recipe. Unknown recruitment and held-out repeat errors prevent self-certification by solving a single convex system. The shared-root worker provides ordinary integrity checks with limited adversarial isolation. No demonstrated shortcut or fairness failure warrants repair.
