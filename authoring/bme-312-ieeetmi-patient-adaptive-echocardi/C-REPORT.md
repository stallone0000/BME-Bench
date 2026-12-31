# Role C Independent Engineering, Real-Systems & Anonymity Audit · Round 1

- **Task ID**: `bme-312-ieeetmi-patient-adaptive-echocardi` (`T02_BIIP_TECH`, stack: `imaging-gpu`, CPU-only execution)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**
- **Harbor 0.28.0 Native Receipts Verified**: `oracle = 1.0` (`69/69`, `0` exceptions, `46.28 s`, `363.54 MiB` peak RSS), `nop = 0.0` (`7/24`, `0` exceptions, `0.44 s`)

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Requirement | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, IEEE TMI (`10.1109/tmi.2026.3691009`), arXiv `2508.08782v2` (4 May 2026). |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | PASS | `paper.txt`: `73,313` bytes; `paper.pdf`: `8,058,708` bytes, valid PDF 1.7 (`%PDF-1.7`). |
| `PROVENANCE.md` Paper -> Repo mapping | PASS | Maps Sections I, II-A (Eqs. 1–2), II-B (Eqs. 3–7), III-A (Eqs. 8–9), III-B (Eqs. 10–14), Algorithm 1 (lines 1–26), and IV–V directly to `ulsa/transmit_time.py`, `ulsa/active_sampling_temporal.py`, `ulsa/agent.py`, `ulsa/buffer.py`, `ulsa/entropy.py`, `ulsa/selection.py`, `ulsa/metrics.py`, and `benchmarking_scripts/eval_echonet_dynamic.py`, and clearly documents the Round 1 dual-receive extension. |
| `upstream-repo/` pinned `head_sha` | PASS | `git rev-parse HEAD` == `5f57aba668eb34054b8ced817c666b7d18a51ca2`; remote `https://github.com/tue-bmd/ulsa`. |
| Substantive upstream integration on critical path | PASS | Exact line overlap against `upstream-repo/ulsa/`: `environment/buffer.py` (`96.7%`, 29/30 lines), `environment/entropy.py` (`96.7%`, 59/61 lines), `environment/agent.py` (`68.3%`, 95/139 lines preserving `AgentState`, `recover`, `beliefs_to_recovered_frame`, `hard_projection`). `c2_standalone_bypass` fails `F01_integrity_and_antibypass` with reward `0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Full-tree leak scan** across `tasks/bme-312-ieeetmi-patient-adaptive-echocardi/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title, author surnames (`van Nierop`, `Nolan`, `Stevens`, `van Sloun`), venue (`IEEE`, `TMI`), DOI (`10.1109`), arXiv/bioRxiv IDs (`2508.08782`), GitHub/GitLab URLs, upstream identifiers (`tue-bmd`, `ulsa`, `echonet`, `zea`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **Symlinks & archives**: **0 symlinks**, **0 archive/wheel files** in `tasks/bme-312-ieeetmi-patient-adaptive-echocardi/`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T02_BIIP_TECH"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.
- **Immutable file checksums**: All 5 SHA-256 digests in `tests/verifier.py` (`IMMUTABLE_FILES_SHA256`) match `environment/{agent.py,buffer.py,entropy.py,CONTRACT.md,smoke.py}` and `PUBLIC-HANDOFF.md` bit-for-bit.

---

## 3. Real-BME-Systems Authenticity Audit

- **Container & runtime hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets deterministic thread pins (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), runs 100% offline, and stays well inside `<= 3 GiB` memory (`363.54 MiB` peak RSS) and `600 s` timeout (`46.28 s` verifier runtime, `12.96×` headroom).
- **Biomedical imaging physics authenticity**: Executes a genuine sequential Bayesian active-sensing 96×96 polar B-mode echocardiography pipeline (150 mm depth, 1540 m/s sound speed, 25 ms frame cadence over 450 ms, 12 focused transmits per frame partitioned into 4 calibrated reference lines `H` and 8 drifting/clutter-prone fast-path lines `F`). Models nonrigid apical myocardial contraction/torsion, probe drift/steps, independent mitral leaflet echoes, correlated log-envelope speckle decorrelation, distal acoustic shadowing, and dual-receiver gain/TGC jumps, clipping, and moving clutter bands.
- **Reference solution integrity (`solution/`)**: `solve.sh` only copies `/solution/{perception,selection}.py` into `/workspace`. `perception.py` implements joint deformable 2D DCT displacement tracking + distal shadow/TGC modeling + robust IRLS fast-receiver calibration + antithetic uncertainty particle generation. `selection.py` implements dynamic-programming joint 4-reference / 8-fast transmit scheduling balancing interface coverage, rolling 3-frame sector refresh, and particle entropy/variance. Zero cheating, zero `/tests/` references, zero external data.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit

- **No recipe leakage & non-triviality**: `CONTRACT.md` defines geometry, physics, observation model, interface invariants, and scoring formulas completely and unambiguously without revealing algorithmic recipes. The problem is neither a tiny self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem.
- **Oracle headroom (`>= 15%` on every continuous axis)**:
  - Pooled margins (80 cines): Image **+19.68%**, Fast recovery **+23.66%**, Motion **+17.68%**, Reference regret **+21.03%**, Refresh **+21.10%**, Interval **+16.07%**.
  - Worst-regime margins (across all 8 regimes): Image **+21.26%** (`R5`), Fast recovery **+24.57%** (`R2`), Motion **+18.26%** (`R5`), Reference regret **+18.54%** (`R4`), Refresh **+22.27%** (`R3`), Interval **+16.91%** (`R5`).
- **Control matrix verification** (independently verified against `authoring/.../b-controls/logs/*/results.json`, all generated after final task edits):
  - `c1_nop`: `7/24`, reward `0.0`
  - `c2_standalone_bypass`: `21/69`, fails `F01_integrity_and_antibypass` + 9 families, reward `0.0`
  - `c3_decoupled_static`: `15/69`, fails all 8 regimes + pooled, reward `0.0`
  - `c4_strong_competent` (rigid shift + Huber-IRLS + DP `H` + greedy `F`): `15/69`, fails all 8 regimes + pooled, reward `0.0`
  - `c5_r0_winner` (exact archived Round 0 winning strategy from `HARBOR-SOL62M-R0.json`): `15/69`, fails all 8 regimes + pooled (`image=0.0712`, `fast_recovery=0.0875`, `reference_regret=0.7677`, `refresh=2.6612`), reward `0.0`
  - `c6_strong_nonrigid` (nonrigid flow + sequential Huber calibration): `44/69`, fails all 8 regimes + pooled (`reference_regret=0.2993 > 0.1870`, `refresh=1.0804 > 0.8900`, `interval=0.1013 > 0.0950`), reward `0.0`

---

## 5. Native Harbor 0.28.0 Receipts & Hidden Verifier Ground-Truth Spot-Checks

### Verified Harbor 0.28.0 Artifacts
- **Oracle** (`synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-oracle/bme-312-ieeetmi-patient-adaptive__jFy6Gd3`):
  - Timestamps: `2026-12-31T12:30:35Z` – `12:31:42Z` (strictly after final task file modification at `12:28Z`).
  - `verifier/reward.txt` == `1.0`, `result.json` has `exception_info: null` (`n_errors: 0`).
  - `verifier/results.json`: `69/69` checks passing across all 13 families (`F01`, `F02`, `F03`, `R1`–`R8`, `F12`, `F13`), `elapsed_sec = 46.28`, `peak_rss_mib = 363.54`.
- **NOP** (`synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-nop/bme-312-ieeetmi-patient-adaptive__5L98HiH`):
  - Timestamps: `2026-12-31T12:31:52Z` – `12:32:14Z`.
  - `verifier/reward.txt` == `0.0`, `result.json` has `exception_info: null` (`n_errors: 0`).
  - `verifier/results.json`: `7/24` passed, `17` failed, `elapsed_sec = 0.44`, `peak_rss_mib = 81.34`.

### Direct Ground-Truth Spot-Checks (`tests/verifier.py` & `tests/synth_cines.py` vs `CONTRACT.md`)
1. **Optimal 4-line coverage DP (`compute_optimal_4line_coverage`) & Reference Regret**: Directly imported `compute_optimal_4line_coverage`, `compute_set_coverage`, and `frame_regret_value` from `tests/verifier.py` and validated against exhaustive brute-force over 30 random and boundary weight arrays (`n=22`): **30/30 exact matches (`< 1e-11`)**, plus `M=0` constant-frame guard returns `0.0`. Centered angular difference `D`, one-sided endpoints, `0.35` temporal weight, `t=2..18` window, and single post-pooling `sqrt` all match `CONTRACT.md` verbatim.
2. **Rolling Refresh, Winkler Interval & Motion metrics**: Verified `Refresh` averages squared minimum distance over `t=3..18` against the 3-frame union `B_t ∪ B_{t-1} ∪ B_{t-2}` with no square root; `Interval` averages `(U - L) + 10 * max(0, L - X, X - U)` over all 92 non-`H` columns (including `F`) for `t=1..18`; `Motion` resets `E_0 = 0` at calibration with no division by frame time.
3. **Synthetic Regime Bounds (`tests/synth_cines.py`)**: Verified every regime stays strictly inside `CONTRACT.md` declared bounds: `a in [0.65, 1.35]`, `|b0| <= 0.128 <= 0.13`, `|c0| <= 0.098 <= 0.10`, `sigma_b <= 0.0195 <= 0.020`, `sigma_c <= 0.0148 <= 0.015`, `|A| <= 0.25`, `sigma_n <= 0.0078 <= 0.008`, `rx in [13, 17]`, and `X, Y in [0, 1]`.

---

## Final Decision

All iron-law, real-systems authenticity, anonymity, fairness, control discrimination, and Harbor 0.28.0 verification gates pass with zero defects. Approved **`ready_for_luna`** (`score = 96`).
