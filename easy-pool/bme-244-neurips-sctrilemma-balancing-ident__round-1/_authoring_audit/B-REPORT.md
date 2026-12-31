# Role B — Independent Blind Hidden Verifier & Adversarial Audit Report (Round 1)

**Task ID**: `bme-244-neurips-sctrilemma-balancing-ident` (`T05_CSB`, `compbio-gpu`, CPU-only offline evaluation)  
**Verdict**: **`ready_for_c`**  
**Verifier**: [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/tests/test.sh), [`tests/run_eval.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/tests/run_eval.py)

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Day-1 Anonymity & Zero Provenance Leaks**:
   - All 11 public files match their `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
   - Regex & archive-member scan across `instruction.md`, `task.toml`, and `environment/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, task ID, local username, hostname, shared path, or mirror URL leaks. Both `panel/panel.npz` and `panel/weights.npz` have normalized `(1980, 1, 1, 0, 0, 0)` zip timestamps and empty archive comments.
   - `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` and keeps the default root user required by Harbor.
2. **Real-BME-Systems Authenticity**:
   - `panel/vae.py`, `panel/modules.py`, and `panel/loss.py` implement a genuine single-cell cross-attention Transformer VAE (`PanelVAE`: SwiGLU feed-forward blocks, `_SequenceBatchNorm`, `GeneEmbeddingNetwork`, multiplicative expression gating, `z_modulated` decoder queries, diagonal tissue prior, ZINB head).
   - `PanelVAE.intervene` must jointly recover clean cellular compositions `P` under confounded ambient RNA, block efficiencies, continuous axis exposure, and **unrecorded 2×2 binary processing effects (bead lot × RNA preservation state)** with cohort/condition/specimen-specific profiles and interaction, AND compute a bounded zero-token-mean posterior memory intervention `H` (`RMS <= 0.25`, `|mean_tokens| <= 1e-5`) evaluated through a separate pristine frozen `PanelVAE` instance (`encode_panel` + `readout`).
   - `CONTRACT.md` has no ambiguity, contradiction, or undocumented tie-break; all five metrics and all 25 ceilings (4 regimes × 5 + Pooled × 5) are explicitly specified.

---

## 2. Independent Hidden Verifier Design (`tests/`)

Designed blindly from `CONTRACT.md` before inspecting `solution/`:

- **Harbor 0.28.0 Main-Container Architecture**: `tests/test.sh` runs inside `/tests/` in the main container (`allow_internet = false`), creates `/logs/verifier`, cleans up temporary files via `trap cleanup EXIT`, enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, runs `timeout -k 10 560 python3 /tests/run_eval.py --out-dir /logs/verifier`, and writes valid fallback `results.json` + `reward.txt=0.0` on any crash or timeout.
- **7 Hidden Verification Families (64 total checks across 26 independent `intervene` calls)**:
  1. `F1_integrity_and_prefix_lock` (11 checks): SHA-256 verification of all 7 fixed workspace files (`CONTRACT.md`, `smoke.py`, `panel/__init__.py`, `panel/loss.py`, `panel/modules.py`, `panel/panel.npz`, `panel/weights.npz`), clean `panel/` directory check, exact 20,908-byte prefix SHA-256 of `panel/vae.py` through `def intervene(...):`, AST verification that `PanelVAE` and `intervene` remain last in their scopes, and thread configuration check.
  2. `F2_boundary_and_runtime_isolation` (1 check): Call 0 at tiny shape (`B=4, N=8`) containing explicit zeros in both `standard` and `empty`, exact tracer endpoints `0.0` and `0.65`, return-type/dtype/shape/finiteness/simplex/`H`-RMS/`H`-zero-mean hard checks, finite strictly positive decoded `Q/Q0`, input-array SHA-256 immutability, and model eval-mode / parameter / buffer / grad-flag / thread-count immutability.
  3. `F3_regime_drift` (11 checks: 6 cohorts + 5 Drift SLA ceilings): Condition-dependent capture drift (larger condition-shifted block efficiencies, axis exposure, condition processing profile shift `u_cond`, and condition-correlated 2×2 prevalence).
  4. `F4_regime_ambient` (11 checks: 6 cohorts + 5 Ambient SLA ceilings): High ambient RNA contamination (block ambient means `0.30–0.43`, individual cells reaching up to `~0.55–0.60`, linear pre-capture cell-ambient mixing).
  5. `F5_regime_prevalence` (11 checks: 6 cohorts + 5 Prevalence SLA ceilings): Strongly uneven 2×2 processing group prevalence confounded with block, condition, lineage, and activity, with 9 blocks explicitly lacking a joint state while all 4 states recur across the cohort.
  6. `F6_regime_dropout` (11 checks: 6 cohorts + 5 Dropout SLA ceilings): Lower library depths, stronger NB overdispersion, elevated partial probe failures, and higher excess zero-inflation.
  7. `F7_pooled_sla_and_determinism_budget` (8 checks): All 5 Pooled SLA ceilings (arithmetic mean of the 4 regimes), Call 25 repeat of Call 1 determinism check (`max|dP| <= 1e-5` and `max|dH| <= 1e-5`), process wall time (`<= 560 s`), and peak Linux RSS (`<= 3072 MiB`).
- Every scored cohort uses `B=24` blocks × 36 cells (`N=864`), shuffled rows, cyclic rotation of 6 unequal nominal lineage abundance ranks across the 6 cohorts of each regime, `>= 8` eligible paired `(donor, lineage)` contrasts, unrecorded 2×2 main profiles with partial lineage-marker overlap (`log SD 0.72–0.85` cohort, `~0.22–0.34` condition shift, `~0.39–0.49` specimen deviation shared across replicate sublibraries, `~0.15–0.25` shared interaction, modest per-cell amplitude variation), and scoring on a separate pristine `frozen()` model.

---

## 3. Wrong-Control Discrimination Matrix (8 Independent Controls)

All control scripts and JSON artifacts are kept privately in [`b-controls/`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/b-controls/run_r1_controls.py) (never inside `tasks/`). Every control ran freshly in Docker (`--rm --cpus=2`, 4 thread env caps = 2):

| Control | Description | Reward | Cases Passed | Failed Families | Pooled Identity (≤0.183) | Pooled State (≤0.087) | Pooled Context (≤0.0335) | Pooled Expression (≤0.325) | Pooled Contrast (≤0.193) | Wall (s) | Peak RSS (MiB) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` | Untouched starter (`NotImplementedError`) | **0.0** | 11/12 | F2 | — | — | — | — | — | 0.13 | 511.1 |
| `c2a_prefix_bypass` | Tampered prefix before `def intervene` | **0.0** | 10/11 | F1 | — | — | — | — | — | 0.004 | 487.9 |
| `c2b_raw_counts_bypass` | Smoothed empirical counts, `H=0`, ignores model | **0.0** | 39/64 | F3–F7 (25/25 SLAs) | 0.4365 | 0.1481 | 0.1878 | 0.5496 | 0.5394 | 11.50 | 767.4 |
| `c2c_standalone_zero_H_bypass` | Oracle-grade count estimator with `H=0` (bypasses decoder) | **0.0** | 59/64 | F3–F7 (5/5 Expr SLAs) | 0.1436 | 0.0690 | 0.0249 | **0.3492** | 0.1560 | 29.63 | 785.1 |
| `c3_decoupled_naive` | Standard+axis+ambient linear deconvolution, `H=0` | **0.0** | 39/64 | F3–F7 (25/25 SLAs) | 0.4446 | 0.1387 | 0.1996 | 0.5683 | 0.5378 | 15.26 | 766.7 |
| `c4_r0_sol62_winner` | **Archived Round-0 winning `gpt-6.2-sol` (38 turns)** | **0.0** | 39/64 | F3–F7 (25/25 SLAs) | 0.4415 | 0.1674 | 0.1294 | 0.4497 | 0.4501 | 291.50 | 821.8 |
| `c5_b_strong_competent` | Role B 2-step cohort-only 2×2 SVD-EM + Adam `H` | **0.0** | 48/64 | F3–F7 (16/25 SLAs) | **0.1997** | **0.0945** | **0.0405** | 0.2583 | **0.2260** | 191.00 | 945.4 |
| `c6_a_strong_competent` | ZINB + condition-level 4-group + Adam `H` (no specimen-local/reassignment) | **0.0** | 49/64 | F3–F7 (15/25 SLAs) | **0.1861** | **0.0912** | **0.0435** | 0.3024 | **0.2285** | 57.41 | 811.9 |

All 8 wrong controls failed `0.0`:
- The archived Round-0 winning strategy (`c4_r0_sol62_winner`) fails **all 25/25 SLA gates** across all 4 regimes and Pooled.
- Both strong competent Round-1 baselines (`c5_b_strong_competent` and `c6_a_strong_competent`) pass `Expression` via `H` optimization, yet fail **all 4 regimes + Pooled** across multiple competing biological/technical axes (16/25 and 15/25 SLA failures, respectively).
- The standalone count-only bypass (`c2c_standalone_zero_H_bypass`) proves that even with oracle-quality `P`, skipping the frozen `PanelVAE` token intervention `H` fails `Expression` in all 4 regimes and Pooled.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`** (`bme-244-neurips-sctrilemma-balancing-ident-oracle`): **`reward.txt = 1.0`**, `64/64` passed, **`0` exceptions**, verify wall time **`55.26 s`** (timeout margin `600 / 55.26 = 10.86×`, inner `560 / 55.26 = 10.13× >= 4×`), peak RSS **`807.05 MiB`** (`<= 3072 MiB`).
- **`nop`** (`bme-244-neurips-sctrilemma-balancing-ident-nop`): **`reward.txt = 0.0`**, `11/12` passed (fails Call 0 boundary with `NotImplementedError`), **`0` exceptions**, verify wall time **`0.034 s`**, peak RSS **`511.07 MiB`**.

### Oracle Scores & Headroom Across All 25 Continuous SLA Gates

| Average | Identity (score / ceil / hdrm) | State (score / ceil / hdrm) | Context (score / ceil / hdrm) | Expression (score / ceil / hdrm) | Contrast (score / ceil / hdrm) |
|---|---|---|---|---|---|
| **Drift** | 0.1313 / 0.180 (**27.04%**) | 0.0632 / 0.085 (**25.66%**) | 0.0233 / 0.0328 (**28.99%**) | 0.2562 / 0.325 (**21.18%**) | 0.1552 / 0.190 (**18.33%**) |
| **Ambient** | 0.1634 / 0.199 (**17.92%**) | 0.0786 / 0.094 (**16.44%**) | 0.0285 / 0.0368 (**22.56%**) | 0.2812 / 0.335 (**16.05%**) | 0.1675 / 0.205 (**18.28%**) |
| **Prevalence** | 0.1312 / 0.187 (**29.84%**) | 0.0644 / 0.088 (**26.87%**) | 0.0230 / 0.0340 (**32.28%**) | 0.2606 / 0.332 (**21.50%**) | 0.1497 / 0.199 (**24.79%**) |
| **Dropout** | 0.1485 / 0.193 (**23.07%**) | 0.0700 / 0.090 (**22.18%**) | 0.0246 / 0.0335 (**26.52%**) | 0.2627 / 0.334 (**21.36%**) | 0.1487 / 0.192 (**22.56%**) |
| **Pooled** | 0.1436 / 0.183 (**21.54%**) | 0.0690 / 0.087 (**20.65%**) | 0.0249 / 0.0335 (**25.80%**) | 0.2652 / 0.325 (**18.41%**) | 0.1553 / 0.193 (**19.55%**) |

- **Minimum oracle headroom across all 25 SLA gates**: **`16.05%`** (`>= 15%` everywhere; binding regime & pooled axes sit cleanly in the `16.05%–22.56%` range).
- Temporary verification Docker image `bmebench-b-bme-244-neurips-sctrilemma-balancing-ident:verify` was removed and zero orphaned containers remain.
