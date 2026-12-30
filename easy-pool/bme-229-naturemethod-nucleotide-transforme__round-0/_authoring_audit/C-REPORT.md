# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-229-naturemethod-nucleotide-transforme`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`, CPU execution)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Publication Year & Venue (`seed_spec.json`)**: `pub_year = 2025`, `venue = "Nature Methods"`, DOI `10.1038/s41592-024-02523-z`. **PASS**.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-229-naturemethod-nucleotide-transforme/paper.pdf`: Valid PDF 1.5, **38 pages**, `9,982,027` bytes (verified via `pdfinfo`). **PASS**.
  - `authoring/bme-229-naturemethod-nucleotide-transforme/paper.txt`: **95,111 characters** (`>= 14,000` chars required), matches the supplied bioRxiv full-text preprint. **PASS**.
- **Official Upstream Repository**:
  - `authoring/bme-229-naturemethod-nucleotide-transforme/upstream-repo/` exists and `git rev-parse HEAD` resolves to exact pinned SHA `b8338effa8a07928c1565b778e0a06da431828c9`. **PASS**.
- **Provenance Crosswalk & Substantive Critical-Path Integration**:
  - `PROVENANCE.md` maps concrete paper sections/figures/discussion (Methods A.2–A.3, Table 1, A.1, A.1.1, A.1.2, A.1.4, A.5.1, A.5.3, Fig. 1, Fig. 3a–c/f, Discussion pp. 11–12) to exact upstream repo files and line ranges (`nucleotide_transformer/tokenizers.py` lines 24–35 & 434–492, `model.py` lines 221–266 & 283–364, `layers.py` lines 228–376, 474–574, 577–616), independently spot-checked against `upstream-repo/nucleotide_transformer/`.
  - `environment/tokenizers.py`, `environment/model.py`, and `environment/layers.py` run directly on the critical execution path for every panel; `tests/verify.py` verifies exact SHA-256 hashes of `model.py`, `tokenizers.py`, and every byte of `layers.py` outside `# BEGIN COMPILER` .. `# END COMPILER` (confirmed exact match against workspace files). Role B proved `ctrl2_standalone_bypass == 0.0`. **PASS**.

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`; no task-root `README.md`)**:
  - **0** matches for paper title (`Nucleotide Transformer`), authors (`Dalla-Torre`, etc.), venue (`Nature Methods`), DOI (`10.1038/...`, `10.1101/...`), arXiv/bioRxiv/PubMed IDs, or GitHub/GitLab URLs.
  - Note: Adapted source files (`environment/{layers,model,tokenizers}.py`) retain the upstream `# Copyright 2022 InstaDeep Ltd` + CC BY-NC-SA 4.0 license header per open-source license compliance. This contains no paper title, author, venue, DOI, preprint ID, or repository URL, and confers zero shortcut for the synthetic numerical cache-compilation problem.
- **Full Task Directory (`tasks/bme-229-naturemethod-nucleotide-transforme/`)**:
  - **0** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`. **PASS**.

## 3. Real-BME-Systems Authenticity & Infrastructure Audit

- **Authentic Computation**: Executes the adapted 6-mer DNA tokenizer (exact `N`-splitting, 6-mer chunking, singleton remainder handling, 4,104-vocab lookup) and two-layer bidirectional multi-head self-attention + masked LM readout (`Encoder`, `SelfAttentionBlock`, `MultiHeadAttention`, `LMHead`), requiring offline compilation of a shared sparse KV-cache (`K = 30` token positions + `[2, 3, K]` per-layer, per-head log weights) across 4 views (1 intact + 3 masked) with coupled nonlinear replay and exact view-group moment conservation (36 state-bias + 16 occupancy-bias = 52 coupled scalar constraints). Neither a stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper. **PASS**.
- **Dockerfile & Offline Resource Budget**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and requires zero network access or GPU VRAM.
  - Peak RSS observed in native Harbor oracle run: `1,219,936 KiB` (`1,191.3 MiB < 3,072 MiB` limit). Bit-exact deterministic repeat (`max_bias_diff = 0.0`). **PASS**.

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & Solution Integrity**:
  - `CONTRACT.md` specifies exact interface, coordinate conventions, replay equations, and scoring limits without leaking any closed-form algorithm recipe.
  - `solution/solve.sh` patches only the compiler region inside `/workspace/layers.py` with a general Gram-matrix simultaneous pursuit + penalty-continuation BFGS + reduced-Jacobian conservation projection solver; it never reads `/tests/` or hardcodes inputs. **PASS**.
- **Hidden Verifier Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Half-open base overlap (`tests/worker.py:130-139` vs `CONTRACT.md`)**: `for t in range(1, n_tok)` keeps `<cls>` at zero and sets `mem[t, g] = 1.0` iff `max(s, a) < min(e, b)`. Boundary touch `e == a` or `b == s` evaluates to `0.0`. Matches `CONTRACT.md` exactly; stressed by `R06_boundary_touching`. **PASS**.
  2. **Response & Readout formulas (`tests/worker.py:155-158` vs `CONTRACT.md`)**: `non_mask = ref_panel.tokens[1:] != 2` includes `<cls>` and excludes only masks in each respective view; `readout = 0.5 * (rmse(y_c, y_d) + response)`. Matches `CONTRACT.md` exactly. **PASS**.
  3. **View-group moment conservation (`tests/worker.py:160-169` vs `CONTRACT.md`)**: `state_bias` computes RMSE over `[2, 18]` group means (`{0}` vs `{1,2,3}`); `occupancy_bias` computes RMSE over `[2, 2, 4]` group/layer/interval means with equal group weight. Matches `CONTRACT.md` exactly. **PASS**.
  4. **Regime validity & thresholds (`tests/regimes.py:66-86`, `tests/worker.py:21-39`)**: Every generated panel passes `validate_spec` (`480 <= len(dna) <= 560`, `80 <= N <= 125`, `capacity == 30`, 3×12 distinct 6-mer masks, 4 ordered disjoint nonempty intervals), and `POOLED_LIMITS`/`WORST_LIMITS` match `CONTRACT.md` verbatim. **PASS**.
- **Wrong-Control Matrix Verification (`authoring/.../b-controls/out/*/logs/results.json`)**:
  - Confirmed all 6 independent Role B controls scored `0.0` against the frozen hidden verifier:
    - `ctrl1_nop`: `0.0` (`6/7`, `NotImplementedError`)
    - `ctrl2_standalone_bypass`: `0.0` (`7/82`, caught by module immutability + isolated reference replay)
    - `ctrl3_decoupled_static`: `0.0` (`10/94`, fails all 12 regimes / all 6 axes)
    - `ctrl4_strong_competent`: `0.0` (`26/94`, interval+mask+leverage + 2-stage strong-Wolfe L-BFGS, fails all 12 regimes / all 6 axes)
    - `ctrl5_strong_gn`: `0.0` (`23/94`, `ctrl4` + damped Gauss-Newton projection, fails all 12 regimes / all 6 axes)
    - `ctrl6_omp_lbfgs_no_conserve`: `0.0` (`66/94`, Gram-matrix OMP + exact LMHead Gram contraction + 4-stage penalty continuation L-BFGS up to `1e8`; passes all 4 local axes but fails both `state_bias` and `occupancy_bias` across all 12 regimes). **PASS**.
- **Oracle Headroom**: Every continuous SLA has **17.49%–26.88%** headroom (`>= 15%` required across all 6 pooled and all 6 worst metrics), and runtime is `56.524 s` (`10.6x` below `600 s` timeout). **PASS**.

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-229-naturemethod-nucleotide-transforme-oracle/bme-229-naturemethod-nucleotide__kRkovou`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: `counts = {total: 94, pass: 94, fail: 0}` across all 16 families (integrity/isolation, schema/smoke, 12 genomic regimes, pooled & worst SLA, determinism & peak memory), `elapsed_sec = 56.524`, `peak_rss_kib = 1219936` (`1191.3 MiB`), `reward = 1.0`.
- **NOP (`bme-229-naturemethod-nucleotide-transforme-nop/bme-229-naturemethod-nucleotide__tg6YWVD`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errored_trials: 0`
  - `verifier/results.json`: `counts = {total: 7, pass: 6, fail: 1}` (`worker_exception: NotImplementedError`), `elapsed_sec = 1.998`, `reward = 0.0`.

## 6. Final Determination

All hard-reject gates pass with zero defects (`score = 96`). Task `bme-229-naturemethod-nucleotide-transforme` is **approved (`ready_for_luna`)**.
