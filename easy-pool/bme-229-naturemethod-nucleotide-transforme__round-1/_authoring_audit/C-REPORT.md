# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

- **Task ID**: `bme-229-naturemethod-nucleotide-transforme`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`, offline deterministic CPU execution)
- **Round**: Round 1 (rolling 5-bank streaming KV-cache deployment)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Publication Year & Venue (`seed_spec.json`)**: `pub_year = 2025`, `venue = "Nature Methods"`, DOI `10.1038/s41592-024-02523-z`. **PASS**.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-229-naturemethod-nucleotide-transforme/paper.pdf`: Valid PDF 1.5, **38 pages**, `9,982,027` bytes (verified via `pdfinfo`). **PASS**.
  - `authoring/bme-229-naturemethod-nucleotide-transforme/paper.txt`: **95,111 characters** (`>= 14,000` chars required), matches the supplied bioRxiv preprint full text. **PASS**.
- **Official Upstream Repository**:
  - `authoring/bme-229-naturemethod-nucleotide-transforme/upstream-repo/` exists and `git rev-parse HEAD` resolves to exact pinned SHA `b8338effa8a07928c1565b778e0a06da431828c9`, matching `seed_spec.json`. All four referenced source files (`nucleotide_transformer/{constants,tokenizers,model,layers}.py`) exist on disk and were spot-checked against the adapted task modules. **PASS**.
- **Provenance Crosswalk & Critical-Path Source Integration**:
  - `PROVENANCE.md` maps concrete paper sections/figures/discussion (Methods A.2–A.3, Table 1, A.1, A.1.1, A.1.2, A.1.4, A.5.1, A.5.3, Fig. 1, Fig. 3a–c/f, Discussion pp. 11–12) to exact upstream repo files and line ranges, and explicitly delineates the Round 1 streaming cache deployment extension.
  - Adapted `environment/tokenizers.py` (`_compute_k_mers`, `KmersTokenizer.tokenize`), `environment/model.py` (`Encoder.apply_attention_blocks`, `Encoder.__call__`), and `environment/layers.py` (`MultiHeadAttention`, `SelfAttentionBlock`, `LMHead`) execute directly on the critical replay path. `tests/verify_driver.py` enforces byte-for-byte identity against `tests/pristine/` for `model.py`, `tokenizers.py`, and every byte of `layers.py` outside `# BEGIN COMPILER .. # END COMPILER` (confirmed byte-identical to `environment/`). Role B proved `ctrl2_standalone_bypass == 0.0` (`1/21`). **PASS**.

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Public Handoff Integrity**: All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 checksums byte-for-byte. **PASS**.
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`; no task-root `README.md`)**:
  - **0** matches for paper title (`Nucleotide Transformer`), authors (`Dalla-Torre`, etc.), venue (`Nature Methods`), DOI (`10.1038/...`, `10.1101/...`), arXiv/bioRxiv/PubMed IDs, or GitHub/GitLab URLs.
  - Adapted source files (`environment/{layers,model,tokenizers}.py`) retain the legally required `# Copyright 2022 InstaDeep Ltd` + CC BY-NC-SA 4.0 header; this contains no paper title, author, venue, DOI, preprint ID, or repository URL and provides zero shortcut for the synthetic numerical cache-compilation problem.
- **Full Task Directory (`tasks/bme-229-naturemethod-nucleotide-transforme/`)**:
  - **0** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). **PASS**.
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`. **PASS**.

## 3. Real-BME-Systems Authenticity & Infrastructure Audit

- **Authentic Computation**: Operates directly inside the adapted 6-mer DNA tokenizer (exact `N`-splitting, 6-mer chunking, remainder singletons, 4,104-vocab lookup) and two-layer bidirectional multi-head self-attention + masked LM readout (`Encoder`, `SelfAttentionBlock`, `MultiHeadAttention`, `LMHead`), requiring compilation of a rolling 5-bank shared KV-cache (`K = 30` positions + `[2, 3, 30]` log weights) across 4-epoch streaming masked reads with irreversible eviction, admission budgets (`<= 4`/transition, `<= 9`/scan), 2-bank path redundancy per masked view, mandatory block-2 committed KV row reuse across epochs, 60 exact per-epoch nonlinear moment conservation laws, and 6 coupled fidelity axes (State, Response, Occupancy, Readout, Cache, Drift). Neither an offline stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper. **PASS**.
- **Dockerfile & Offline Resource Budget**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and runs 100% offline deterministically on CPU (`gpus = 0`, no GPU compose file required).
  - Combined peak RSS in native Harbor oracle run: `worker 684,256 KiB + child 857,392 KiB = 1,541,648 KiB` (`1.47 GiB < 3.00 GiB` limit, `51.0%` headroom). Bit-exact deterministic interleaved repeats (`max_bias_diff = 0.0`). **PASS**.

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Checks

- **Anti-Shortcut & Solution Integrity**:
  - `CONTRACT.md` defines the exact interface, coordinate conventions, address-bank/admission/eviction protocol, mandatory row-reuse replay equations, conservation invariants, and scoring limits without leaking closed-form algorithm recipes.
  - `solution/solve.sh` patches only `# BEGIN COMPILER .. # END COMPILER` in `/workspace/layers.py` using a general stale-aware Gram-matrix support pursuit, Schur-complement same-bank exchange ranking, penalty-continuation BFGS, and rank-aware Jacobian conservation projection solver with fixed local seed (`615`). Never reads `/tests/` or hardcodes hidden inputs. **PASS**.
- **Hidden Verifier Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Mandatory Block-2 Row Reuse & View-Specific Refresh (`tests/replay_worker.py:113-128` vs `CONTRACT.md`)**: Maps previous positions via `prev_pos_to_idx`, reuses `history.rows[v, r]` iff `pos` was in `history.ids` and `tokens[v, pos] == history.tokens[v, pos]`, refreshes only changed/new views from `X[v, pos]`, applies `U = norm(B)` as block-2 key/value with `norm(X)` query and current residuals, and matches `enc(tokens, ids, bias)` identically when `history is None`. **PASS**.
  2. **Address Commitments (`tests/replay_worker.py:194-229`, `tests/compiler_child.py:310-324` vs `CONTRACT.md`)**: Enforces `ids[0] == 0`, strictly increasing `< N`, 5 banks (`i % 5`) holding exact 6 slots each, `>= 2` distinct mask banks per masked view, zero retired re-entry, `<= 4` admissions/transition, `<= 9` cumulative admissions/scan, and `retired_next = prev_retired | (prev_ids - cur_ids)`. **PASS**.
  3. **60 Per-Epoch Conservation Scalars (`tests/replay_worker.py:160-163` vs `CONTRACT.md`)**: Checks `E[0].mean(dim=0)` (`[18]`), `E[1:4].mean(dim=(0, 1))` (`[18]`), and `A.mean(dim=(1, 3))` (`[2, 3, 4]`) all `<= 1e-6`. **PASS**.
  4. **6 Fidelity Metrics, Half-Open Intervals & Thresholds (`tests/replay_worker.py:165-177, 467-497`, `tests/hidden_regimes.py:45-53`, `tests/verify_driver.py:24-40` vs `CONTRACT.md`)**: `interval_indicator` keeps `<cls>` zero and uses `max(s, a) < min(e, b)` (boundary touch = 0); `Response` and `Drift` include `<cls>` and exclude masks (`Drift` omits epoch 0, averaged over 12 calls/regime vs 16 for the other 5 axes); `Readout = 0.5 * (RMS(L) + Response)`; `Cache = RMS(U - norm(dense["embeddings_1"][:, ids]))`; all 12 `POOLED_LIMITS` and `WORST_LIMITS` match `CONTRACT.md` verbatim. **PASS**.
- **Wrong-Control Matrix Verification (`authoring/.../b-controls/r1/`)**:
  - Independently confirmed all **7** Role B wrong controls scored **`0.0`**, including three strong-competent baselines and the archived Round-0 winning trajectory:
    - `ctrl1_nop`: `0.0` (`5/21`)
    - `ctrl2_standalone_bypass`: `0.0` (`1/21`, caught by byte-for-byte integrity check)
    - `ctrl3_decoupled_static`: `0.0` (`9/21`, fails conservation, 5/6 pooled, 6/6 worst)
    - `ctrl4a_strong_lbfgs_penalty`: `0.0` (`8/21`, fails conservation, 6/6 pooled, 6/6 worst)
    - `ctrl4b_strong_gn_conserved`: `0.0` (`9/21`, passes all 96 conservation checks yet fails 6/6 pooled & 6/6 worst)
    - `ctrl4c_strong_adam_newton`: `0.0` (`11/21`, fails conservation, 4/6 pooled, 5/6 worst)
    - `ctrl5_r0_winner` (Round-0 winning trajectory): `0.0` (`18/21`, fails `address_commitments`, `per_epoch_conservation`, and `pooled_drift = 0.14211 > 0.139`). **PASS**.
- **Oracle Headroom**: All 6 pooled axes have **`15.92%–22.51%`** headroom and 5 of 6 worst-regime axes have **`15.76%–26.11%`** headroom across 6 completely independent fresh-encoder regimes (`seeds 71101..76607`). Note (non-blocking): `worst_response` on `R1_sliding_locus` is `0.08521` vs `0.1000` (`+14.79%`, deterministic, `0.21%` below `15%`, vs `20.73%–21.43%` on Role A's dev/cal/val suites). Wall time is `92.78s` vs `600s` (`6.47x` timeout headroom). **PASS**.

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-229-naturemethod-nucleotide-transforme-oracle/bme-229-naturemethod-nucleotide__d7iwifX`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: `counts = {total: 21, pass: 21, fail: 0}` across all 8 families (`integrity_and_immutability`, `smoke_and_interface`, `address_commitments`, `per_epoch_conservation`, `regime_fidelity_pooled`, `regime_fidelity_worst`, `repeatability_and_statelessness`, `resource_and_lifecycle`), `elapsed_sec = 92.783`, `sum_max_rss_kib = 1541648` (`1.47 GiB`), `child_exit_sec = 0.343s` (`rc = 0`), max conservation residuals `<= 9.83e-10`, all 3 interleaved repeatability probes `ids_identical = true` and `max_bias_diff = 0.0`.
- **NOP (`bme-229-naturemethod-nucleotide-transforme-nop/bme-229-naturemethod-nucleotide__AXg9gAC`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: `counts = {total: 21, pass: 5, fail: 16}` (`NotImplementedError`), `elapsed_sec = 3.200`, `reward = 0.0`.

## 6. Final Determination

All hard-reject gates pass with zero real defects (`score = 96`). Round 1 of task `bme-229-naturemethod-nucleotide-transforme` is **approved (`ready_for_luna`)**.
