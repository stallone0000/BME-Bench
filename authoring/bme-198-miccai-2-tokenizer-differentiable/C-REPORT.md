# BME-Bench v1.0 Role C Independent Audit Report — Round 2

**Task ID:** `bme-198-miccai-2-tokenizer-differentiable` (`T11_BHI`, `neuro-signal`)  
**Verdict:** `ready_for_luna`  
**Audit Score:** **97 / 100**  
**Defects Found:** `0`  
**Platform:** DGX Spark (`linux/arm64`), Docker + Harbor 0.28.0  

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| Publication Year (`2025–2026`) | **PASS** | `seed_spec.json` confirms `pub_year = 2025` (MICCAI 2025, arXiv:2507.00316v2). |
| Full-Text `paper.txt` (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` exists (symlink to prefetched copy), **36,146 bytes**. |
| Valid `paper.pdf` | **PASS** | `authoring/.../paper.pdf` exists (symlink to prefetched copy), valid PDF 1.5 (`pdfinfo`: **15 pages**, **3,036,358 bytes**). |
| `PROVENANCE.md` Section/Repo Mapping | **PASS** | Maps paper §1, §2.1 Fig. 1, §2.2 Fig. 2 & p. 5 equations, §2.3–2.4, and §3 Tables 1–2 / Fig. 5 to `src/model/u2tokenizer/{rma.py,svr.py,tta.py,u2Tokenizer.py}` and clearly documents Round 1 & Round 2 synthetic engineering additions with no patient safety claims. |
| Official `upstream-repo/` & Exact SHA | **PASS** | `git rev-parse HEAD` = `7c9c4d93727eb872e14c678c7d3fb7d043ee7283`, matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/siyou-li/u2tokenizer`). |
| Critical-Path Upstream Code Integration | **PASS** | `environment/codec/rma.py` is byte-for-byte identical to upstream `src/model/u2tokenizer/rma.py`. `codec/svr.py` and `codec/tta.py` preserve upstream `SpatioTemporalAttentionLayer`, `SpatioTemporalSignificanceScoring`, `DifferentiableTokenSelection`, `DynamicMultiScalePooling`, and `MultiHeadCrossAttention` directly on the execution path (`reader.patches`, `reader.series_pack`, `reader.read`), protected by SHA-256 prefix verification, anti-shadowing line checks, and runtime `__code__` anti-monkeypatch verification (`ctrl2_standalone_bypass = 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance / Infra Leak Audit

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`):** Regex scan for paper title, author names, MICCAI, arXiv/bioRxiv IDs, DOIs, GitHub/GitLab URLs, and `u2tokenizer` returned **0 matches**.
- **Entire Task Tree (`tasks/bme-198-miccai-2-tokenizer-differentiable/`):** Regex scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **License Hygiene:** Upstream MIT notice is preserved cleanly in verifier-only `tests/NOTICE` (outside solver view).
- **`task.toml` Hygiene:** `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Public Freeze Parity:** All 10 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Imaging Pipeline:** Operates directly on registered 4-phase CT volumes (baseline, arterial, venous, delayed) with Hounsfield unit clipping and 4 clinical display windows, 4×4 patch aggregation, upstream relative spatio-temporal attention contextualization, sparse 2-track differentiable token selection, dyadic multiscale pooling, coupled delayed-compartment / irreversible exposure / peak-hold enhancement kinetics, 16 post-mix spatial/attenuation/dipole conservation equalities, and reverse-differentiable cross-attention readout with symmetric PSD query Jacobians. Neither a stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Runtime:** `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), runs 100% offline deterministically on CPU (`gpus = 0`), and uses `583.0 MiB` peak RSS (well below the `3072 MiB` / `3 GiB` cap).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-Triviality & Zero Recipe Leakage:** `CONTRACT.md` specifies exact forward operators, conservation equalities, differentiability rules, and quality metrics without leaking optimization or support-selection recipes. Jointly solving discrete 2-track support selection, dyadic multiscale grouping, non-smooth coupled multiphase kinetics, and 16 post-mix conservation constraints (including 9 bilinear dipoles) is genuinely hard and not self-fuzzable or trivially convex.
- **100% Contract Fairness:** Every coordinate/axis convention, HU window, attention width, kinetic parameter (`a=(0.55,0.40,0.15)`, `k=(3,5,9)`), tie-breaking rule (smaller track index `i`, earlier peak on tie, `relu(0)` subgradient `= 0`), conservation tolerance (`2e-8`), PSD tolerance (`1e-10`), autograd tolerance (`2e-9 + 2e-8*|ref|`), and all 10 pooled/worst RMS limits are explicitly documented in `instruction.md` and `environment/CONTRACT.md`. Zero flaky timing microbenchmarks.
- **Oracle Cleanliness & Headroom:** `solution/solve.sh` cleanly appends `compressor.py` and `response.py` strictly after `# === Extension point ===` without reading `/tests/` or tampering with fixed operators. Oracle achieves **`+17.0%` to `+23.9%`** fair headroom across all 10 continuous SLAs (all `>= 15%`) in **`59.98s`** (`10.0×` margin vs `600s` timeout).
- **Wrong-Control & Round-1 Regression Discrimination:** Verified Role B's `b-controls/r2/` summary artifacts:
  - `ctrl1_nop`: `reward = 0.0` (`7/45`)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`6/45`; caught by `upstream_integrity` anti-shadowing, parity, and anti-monkeypatch checks)
  - `ctrl3_decoupled_kmeans_static`: `reward = 0.0` (`16/45`; fails conservation, all 6 regimes, all 5 pooled groups)
  - `ctrl4_r1_winner` (archived Round-1 winner, default 2-thread BLAS): `reward = 0.0` (cleanly caught by `timeout 580`)
  - `ctrl4_r1_winner_blas1` (Round-1 winner replayed with 1-thread BLAS): `reward = 0.0` (`30/45`; fails 4 hidden families: `conservation` 0/12 + 3 clinical regimes on `enhancement_curve`)
  - `ctrl5_strong_competent_r2` (4-phase k-means++ + Adam/L-BFGS + Newton projection on `m_fine`): `reward = 0.0` (`16/45`)
  - `ctrl6_strong_conserved_r2` (dyadic 4-phase k-means++ + progressive top-8→top-2 L-BFGS + exact Gauss-Newton 16-equality manifold projection on `(w, m_fine)`): `reward = 0.0` (`26/45`; passes 10/12 conservation yet still fails all 6 clinical regimes and all 5 pooled quality groups)

---

## 5. Verified Native Harbor 0.28.0 Receipts

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Timestamp & Checksum Integrity:** All task files predate both Harbor runs (`tests/test.sh` & `tests/run_verifier.py` last modified `2026-12-31 13:45:23`; `nop` finished `13:45`, `oracle` ran `13:46:03–13:47:17`). Both trials record identical `task_checksum = b8741dec86fad968dd5ca1099dd25384be465b05fb354340755c5a2e65f454d6`.
- **Oracle (`bme-198-miccai-2-tokenizer-differentiable-oracle`):**
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `45/45` checks passed across all 12 families, `elapsed_sec = 59.984`, `peak_rss_mib = 582.98`, max conservation residual `8.810e-13`, max readout/autograd tolerance ratio `8.313e-7`.
- **Nop (`bme-198-miccai-2-tokenizer-differentiable-nop`):**
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `7/45` passed (`upstream_integrity` 6/6, `resource_budget` 1/1; all 38 functional/conservation/regime/pooled checks failed), `elapsed_sec = 0.144`.

---

## 6. Independent Ground-Truth Spot-Checks (Executed in `bmebench-base-neuro-signal:arm64`)

Executed 5 targeted contract vs hidden-verifier checks inside a read-only offline container:
1. **`peak_hold` forward & reverse-autograd parity (`reader.peak_hold` vs `hidden_reference.ref_peak_hold`)** including exact 3-phase peak ties (`p=1,2,3`) and `delta = 0` (`relu(0)` subgradient `= 0`): max forward diff = `4.44e-16`, max gradient diff = `8.88e-16`.
2. **Query Jacobian formula (`hidden_reference.ref_response` vs `torch.autograd.functional.jacobian`)**: max diff = `1.33e-15`.
3. **All 12 hidden scored studies (`hidden_phantoms.REGIME_SPECS`)**: strictly within `CONTRACT.md` input ranges (`T ∈ [6,32]`, `H,W ∈ [16,48]` multiples of 4, `s ∈ [1,5]`, `M ∈ [1,128]`, `q ∈ [-5,5]`, positive normalized gates, `slots = 24`).
4. **All 7 adversarial readout cases (`build_readout_autograd_cases`)**: strictly within `CONTRACT.md` synthetic bounds (`x ∈ [-5,5]`, `q ∈ [-5,5]`, `field ∈ [-60,60]`, `masses ∈ [-20,20]`, positive gates scaled in `[0.8,1.7]`).
5. **16 post-mix conservation equalities (`compute_conservation_errors`)**: exact match to `CONTRACT.md` (3 baseline spatial means + 4 phase attenuation means + 9 post-mix signed spatial enhancement dipoles).

---

## 7. Final Decision

Zero defects identified across provenance, anonymity, real-systems authenticity, fairness, hidden verifier rigor, Harbor receipts, and baseline discrimination. Approved immediately as **`ready_for_luna` (score 97/100)**.
