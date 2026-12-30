# BME-Bench Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-198-miccai-2-tokenizer-differentiable`
- **Theme / Stack**: `T11_BHI` / `neuro-signal`
- **Audit Round**: Round 1 (post-R0 upgrade adding 4-phase registered CT contrast kinetics, 2-sparse trajectory selection, non-decreasing `peak_hold` register, 7 exact fine-block conservation constraints, and enhancement-curve quality axis)
- **Final Decision**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Real Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding Verification

- **Seed Metadata (`seed_spec.json`)**: `pub_year = 2025` (MICCAI 2025), `head_sha = 7c9c4d93727eb872e14c678c7d3fb7d043ee7283`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-198-miccai-2-tokenizer-differentiable/paper.txt`: exists (`36,146` bytes `>= 14,000` chars).
  - `authoring/bme-198-miccai-2-tokenizer-differentiable/paper.pdf`: exists (`3,036,358` bytes, valid `%PDF-` header).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from paper §§1, 2.1–2.4, 3 (Figs. 1–5, Tables 1–2, unnumbered equations) to upstream source files (`src/model/u2tokenizer/rma.py`, `svr.py`, `tta.py`, `u2Tokenizer.py`, etc.), plus transparent documentation of Round 1 engineering extensions.
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified `git rev-parse HEAD` == `7c9c4d93727eb872e14c678c7d3fb7d043ee7283` (exact match).
  - Verbatim upstream source integration on critical execution path:
    - `environment/codec/rma.py`: `72/72` (`100.0%`) non-empty lines verbatim from `upstream-repo/src/model/u2tokenizer/rma.py`.
    - `environment/codec/svr.py` (pre-extension): `84/91` (`92.3%`) non-empty lines verbatim from `upstream-repo/src/model/u2tokenizer/svr.py`.
    - `environment/codec/tta.py` (pre-extension): `53/56` (`94.6%`) non-empty lines verbatim from `upstream-repo/src/model/u2tokenizer/tta.py`.
  - Upstream modules are actively executed on the critical path via `codec/reader.py` (`patches`, `pack`, `read`, `series_pack`) and protected by SHA-256 prefix/file checks and runtime `__code__` anti-monkeypatch verification (`r1_ctrl2_standalone_bypass == 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: Comprehensive case-insensitive grep confirmed **zero** occurrences of paper title, authors, venue (`MICCAI`), DOI, arXiv ID (`2507.00316`), GitHub/GitLab URLs, upstream repo name (`u2tokenizer`), or dataset names (`CT-Rate`, `AMOS-MM`, `AbdomenAtlas`).
- **Entire task directory (`tasks/bme-198-miccai-2-tokenizer-differentiable/**`)**: Confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Hidden tests (`tests/**`, excluding preserved MIT `tests/NOTICE`)**: Zero provenance leaks; `tests/NOTICE` cleanly preserves the upstream MIT copyright notice outside solver visibility.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `category = "T11_BHI"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Dockerfile**: Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), runs 100% offline deterministically on CPU.
- **Authentic Biomedical Engineering Computation**: Models registered 4-phase (baseline, arterial, venous, delayed) volumetric CT patch encoding (patient-coordinate axes, 4 clinical HU windows, upstream relative spatiotemporal attention contextualizer), non-decreasing acquisition-order contrast enhancement `peak_hold` kinetics across 6 clinical regimes (LI-RADS hypervascular HCC washout, delayed cholangiocarcinoma/hemangioma crossover, thoracoabdominal lung-dome multiscale gate skew, calcified plaque/metal CTA, anisotropic slice spacing, low-SNR renal excretory), 2-sparse slot selection with pre-register dyadic pooling, 7 exact physical moment-conservation equalities, and reverse-differentiable cross-attention readout + query-sensitivity covariance Jacobian.
- **Oracle Solution Integrity (`solution/solve.sh`, `compressor.py`, `response.py`)**: Cleanly splices below `# === Extension point ===` in `codec/svr.py` and `codec/tta.py`. Uses principled multi-start clustering, smoothed peak-hold support search, discrete segment exchange, augmented-Lagrangian + manifold-projection conservation, and exact centered covariance readout via `codec.reader.read`. Zero `/tests/` access, zero monkeypatching, deterministic.
- **Resource Budget**: Oracle peak RSS `582.44 MiB` (`<= 3072 MiB`), total verifier wall time `80.704s` (`<= 600.0s`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-Triviality & Anti-Shortcut**: Joint discrete-continuous 2-sparse trajectory selection + dyadic pre-peak-hold pooling + non-smooth `peak_hold` + 7 exact conservation equalities is non-convex and cannot be solved by naive quadrature or standard heuristic pipelines. `CONTRACT.md` specifies exact mathematical definitions, tolerances, and thresholds without leaking solver recipes.
- **Discrimination Controls (`b-controls/r1/r1_controls_summary.json`)**: All 6 controls fail (`reward = 0.0`):
  - `r1_ctrl1_nop`: `0.0` (`5/42`).
  - `r1_ctrl2_standalone_bypass`: `0.0` (`12/42`, caught by `no_runtime_monkeypatch` + conservation + quality).
  - `r1_ctrl3_decoupled_baseline`: `0.0` (`13/42`).
  - `r1_ctrl4_r0_dense_quadrature` (archived R0 winning strategy): `0.0` (`13/42`, fails conservation & all 12 studies at `3.5x–5.2x` over limits).
  - `r1_ctrl5_strong_kmeans_lbfgs` (4-phase K-means++ + pair ordering + L-BFGS + exact Newton-KL conservation): `0.0` (`25/42`, passes integrity/autograd/conservation but fails all 12 studies & 5 pooled limits at `2.7x–4.6x` over limits).
  - `r1_ctrl6_strong_annealed_top2_lbfgs` (hierarchical K-means + 250-step annealed soft-to-sharp Adam + top-2 + 100-step L-BFGS + exact Newton-KL conservation): `0.0` (`25/42`, fails all 12 studies & 5 pooled limits at `1.8x–2.9x` over limits).
- **Fair Oracle Headroom**:
  - `log_evidence`: pooled `0.00498 / 0.00855` (`+41.8%`), worst `0.00883 / 0.01150` (`+23.2%`).
  - `location`: pooled `0.00683 / 0.00990` (`+31.0%`), worst `0.01067 / 0.01355` (`+21.2%`).
  - `attenuation_windows`: pooled `0.00404 / 0.00565` (`+28.5%`), worst `0.00509 / 0.00736` (`+30.9%`).
  - `query_sensitivity`: pooled `0.00761 / 0.00924` (`+17.7%`), worst `0.00947 / 0.01140` (`+17.0%`).
  - `enhancement_curve`: pooled `0.00143 / 0.00204` (`+30.1%`), worst `0.00223 / 0.00290` (`+23.0%`).
  - Every axis satisfies `>= 15%` headroom with zero host-load microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check

- **Harbor Oracle Receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-198-miccai-2-tokenizer-differentiable-oracle/bme-198-miccai-2-tokenizer-diffe__vHTie8a`):
  - `started_at = 2026-12-30T09:34:34Z`, `finished_at = 2026-12-30T09:36:10Z` (strictly after latest task file modification at `09:34:33Z`).
  - `exception_info = null`, `verifier/reward.txt = 1.0`, `verifier/results.json`: `42 / 42` passed across all 12 families, `elapsed_sec = 80.704`, `peak_rss_mib = 582.44`.
- **Harbor Nop Receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-198-miccai-2-tokenizer-differentiable-nop/bme-198-miccai-2-tokenizer-diffe__LEgjU8y`):
  - `started_at = 2026-12-30T09:36:14Z`, `finished_at = 2026-12-30T09:36:34Z`.
  - `exception_info = null`, `verifier/reward.txt = 0.0`, `verifier/results.json`: `5 / 42` passed (`37` failed), `elapsed_sec = 0.777`.
- **Ground-Truth Spot-Checks Against `CONTRACT.md`**:
  1. **Saliency top-2 tie-break & fixed-index backward (`tests/hidden_reference.py:ref_series_pack`, `tests/hidden_phantoms.py:readout_saliency_ties`)**: Verified `torch.argsort(saliency, dim=1, descending=True, stable=True)[:, :2]` selects smaller track index `i` on exact 4-way ties and matches `codec/reader.py:series_pack` identically while keeping selected indices fixed during backward.
  2. **Acquisition-order `peak_hold` strict-greater tie routing (`tests/hidden_reference.py:ref_peak_hold`, `tests/hidden_phantoms.py:readout_peak_ties`)**: Verified `torch.where(delta > peak, delta, peak)` matches `CONTRACT.md` ("strictly greater than peak ... differentiate the earlier peak on a tie") identically to `codec/reader.py:peak_hold`.
  3. **Input domain, conservation, PSD, autograd tolerances, and inclusive RMS limits (`tests/hidden_phantoms.py`, `tests/run_verifier.py`)**: Verified all 12 scored studies satisfy `T in [6,32]`, `H,W in [16,48]` multiples of 4, `s in [1,5]`, `M in [1,128]`, `questions in [-5,5]`, positive normalized `gates`; all 6 readout autograd cases satisfy in-range logits `[-60,60]`/`[-20,20]` and columnwise gate multipliers in `[0.8, 1.7]`; tolerances (`2e-8` conservation, `1e-12` interleave, `1e-10` PSD, `2e-9 + 2e-8 |ref|` autograd) and inclusive `<=` pooled/worst comparisons match `CONTRACT.md` verbatim.
