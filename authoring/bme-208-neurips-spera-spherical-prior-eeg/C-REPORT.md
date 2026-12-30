# Role C Independent Engineering, Real-Systems & Anonymity Audit — Round 1

- **Task ID**: `bme-208-neurips-spera-spherical-prior-eeg`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0, CPU-only, 2 threads)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Grounding

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (NeurIPS 2026, arXiv:2610.10571v2, 3 Nov 2026) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | `paper.txt` = **169,322 bytes**; `paper.pdf` = **14 MiB**, `PDF document, version 1.7` (valid symlink targets) | PASS |
| `PROVENANCE.md` Section/Eq → Upstream Repo mapping | Maps §3.1/Fig 1/Eq 1, §3.2/Tables 3–4, §3.3/Eqs 2–4 & App. F.2–4, §3.4/Eqs 5–6, §4.1–4.3/App. D & H to `spera/{encoder,layers,spatial,config,rsreg,masking,predictor}.py` and `spera/pretrain/{utils,trainer}.py` | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `8fcefeda3d5021148376ac82599f6219a6f5f732` (exact match to `seed_spec.json` and `PROVENANCE.md`) | PASS |
| Substantive upstream source-code integration on critical path | `environment/eeg/{spatial,encoder,layers,config}.py` share **94.8%–100.0%** verbatim non-empty lines with `upstream-repo/spera/`; `views.py` adapts `compute_logspec_view` and `encode_teacher_targets`; `tests/verify.py` verifies `PairwiseLegendreBias.forward` invocation and negative-scale sensitivity (`ctrl2_standalone_bypass` fails `0.0`) | PASS |

---

## 2. Day-1 Anonymity & Environment Hygiene Check

- **Zero provenance or local-environment leaks in `tasks/bme-208-neurips-spera-spherical-prior-eeg/`**:
  - Case-insensitive recursive regex scan across all files under `tasks/bme-208-neurips-spera-spherical-prior-eeg/` returned **0 matches** for paper title (`SPERA`), authors, venue (`NeurIPS`), arXiv/bioRxiv/DOI/GitHub/GitLab URLs, `http(s)://`, `PolyForm`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - No stray hidden files or unrequested `README.md` files exist in `tasks/`.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`** section.
- **`environment/Dockerfile` compliance**:
  - Uses authorized `bmebench-base-neuro-signal:arm64` base image, retains default `root` user, sets 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically, and stays well under the 3 GiB RAM budget (`571.74 MiB` peak RSS).
- **Exact clean reference mirror**:
  - `diff -ru environment/eeg tests/ref_eeg` returned 0 differences; `tests/test.sh` and `solution/solve.sh` are executable.

---

## 3. Real-BME-Systems Authenticity, Anti-Shortcut & Fairness Audit

- **Real BME Systems Authenticity**:
  - Genuine causal streaming EEG inverse recovery and switching linear-Gaussian state-space filtering under moving spherical cap geometry (`F(cap)` vs fixed nominal grid `G = F(xyz)`), persistent 2D cable traction drive (`w`, `drive`), persistent per-electrode RC front-end charge memory (`H`), time-varying spanning-tree differential montages (`D`), split-bank burst onset uncertainty (`d`), and coupled Markov contact fault dynamics (`e`, `h`, `k`, AR(1) `a`).
  - Evaluated end-to-end on reconstructed 2-second scalp ensembles via the frozen upstream hybrid Transformer (`encode_teacher_targets`), pairwise 1–45 Hz log-spectral relations (`compute_logspec_view`), and log-power CRPS. Not a toy JSONL puzzle or black-box `.fit()` wrapper.
- **No Solution Cheating**:
  - Inspected `solution/solve.sh`, `solution/field.inc`, `solution/recover.inc`, and `solution/inference.py`. Solution strictly extends `eeg/spatial.py` and `eeg/encoder.py` below `# BEGIN EXTENSION`, never reads `/tests/`, and implements a principled causal GPB1 moment-matched Gaussian mixture filter with 32 centered posterior draws.
- **Anti-Shortcut & Discrimination Matrix (Round 1)**:
  - Verified directly from `authoring/.../b-controls-r1/logs/*/results.json`:
    - `blind_bayes` (independent blind reference): **61/61** (`reward = 1.0`, `113.1s`).
    - `ctrl1_nop` (untouched starter): **11/61** (`reward = 0.0`).
    - `ctrl2_standalone_bypass` (NumPy Legendre bypass ignoring `PairwiseLegendreBias.forward`): **60/61** (`reward = 0.0`, fails `F1_integrity_and_isolation::lead_field_uses_upstream_forward`).
    - `ctrl3_decoupled_nomem` (full filter omitting electrode memory `H`): **45/61** (`reward = 0.0`, fails `F4`–`F8`).
    - `ctrl4_strong_competent_map_mean` (strong causal Kalman + `F(cap)` + exact Woodbury likelihoods, MAP `(e,d)` + `S=1` posterior mean): **56/61** (`reward = 0.0`, fails `F4`, `F5`, `F7`, `F8`).
    - `ctrl5_strong_competent_static_cap` (full filter + `H` + `S=32` + Markov `(h,k)` using static `G` instead of moving `F(cap)`): **42/61** (`reward = 0.0`, fails `F4`–`F8`).
    - `ctrl6_round0_strategy` (archived Round 0 winning strategy): **38/61** (`reward = 0.0`, fails all 5 performance families `F4`–`F8`).
- **Contract Clarity & Oracle Headroom**:
  - `CONTRACT.md` specifies the complete conditional acquisition law, API signatures, hard invariants, metric equations, and all 30 ceilings without leaking closed-form solver recipes.
  - Across all 30 continuous cells (5 populations × 6 axes), oracle headroom ranges from **`+16.86%`** (`pooled.voltage`) to `+75.87%` (`mobile.clock`), meeting the `>= 15%` fair headroom requirement on every metric while keeping binding continuous axes (`voltage`, `latent`, `frontal.relation`) tightly calibrated (`16.86%–23.65%`).

---

## 4. Native Harbor 0.28.0 Receipts Verification

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-208-neurips-spera-spherical-prior-eeg-{oracle,nop}` (no redundant `harbor run` needed):

| Check | Oracle (`__iLAJ9kh`) | Nop (`__uNhi2Gk`) |
|---|---|---|
| `task_checksum` match & post-edit freshness | `a60d18acf60d2d7cd941c43f68669bc0466d183bc2d10276430a327210e3fc75` (ran `10:48:12Z`, after final task edit `10:32:01Z`) | Identical checksum (ran `10:50:56Z`) |
| `verifier/reward.txt` | `1.0` | `0.0` |
| `result.json` `exception_info` | `null` (`reward_valid: true`) | `null` (`reward_valid: true`) |
| `verifier/results.json` counts | **61 / 61** passed across `F1`–`F8` (all 320 recordings / 12,800 gates) | **11 / 61** passed (`50` failed) |
| Verifier elapsed & peak RSS | `140.424s` (`4.27x` margin under `600s`), `571.74 MiB` (`<< 3072 MiB`) | `0.390s`, `513.76 MiB` |

---

## 5. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Anti-bypass probe (`verify.py:318-351`) vs `CONTRACT.md`**:
   - `CONTRACT.md` defines `F(U)` as the site-to-pole block of `PairwiseLegendreBias.forward` on `[U; poles]`, mean-centered and population-std normalized in float64. Flipping `spatial_bias_scale = -1.0` negates the forward output and thus negates `G`. Both Role A's oracle and Role B's blind reference match `ref_eeg` to `4.44e-16`, while standalone Legendre re-implementations fail cleanly. Fair and exact.
2. **Log-Power CRPS (`verify.py:187-199`) vs `CONTRACT.md`**:
   - `verify.py` removes patch mean, applies periodic length-200 Hann window, computes unnormalized `torch.fft.rfft`, clamps squared magnitude at `1e-6`, takes natural log on integer bins `1:46` (1..45 Hz inclusive), and computes `mean_i |u_i - v| - 0.5 * mean_{i,j} |u_i - u_j|` using the exact sorted-order identity `2 * sum((2k - S + 1) * u_(k)) / S^2`. Exact match to `CONTRACT.md`.
3. **Acquisition Law, Subspace Invariant & Ceilings (`workloads.py:14-315`, `verify.py:88-186`) vs `CONTRACT.md`**:
   - Verified 1-to-1 correspondence for oscillator rotation/innovation, motion `w` AR(1) evolution, spanning-tree incidence `D`, coupled `(h, k)` Markov retention/renewal, fresh gate-wise AR(1) contact artifact `a`, persistent electrode memory `H`, split-bank burst storage with zero padding, float64 `G G+` subspace residual (`<= 2e-4`), simplex tolerances (`[0, 1 + 1e-6]`, sum within `1e-6`), replay determinism (`dw <= 1e-5`, `dc/de <= 1e-6`), and all 30 ceiling values. Zero discrepancies.

---

## 6. Final Decision

All mandatory audit gates pass with zero defects. Approved as **`ready_for_luna`** with score **96 / 100**.
