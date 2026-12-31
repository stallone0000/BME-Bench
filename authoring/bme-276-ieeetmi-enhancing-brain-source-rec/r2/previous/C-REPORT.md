# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-276-ieeetmi-enhancing-brain-source-rec` (Round 1)

- **Task ID**: `bme-276-ieeetmi-enhancing-brain-source-rec` (`T07_NRE`, stack `neuro-signal`)
- **Audit Scope**: Independent Round 1 review of task package (`tasks/bme-276-ieeetmi-enhancing-brain-source-rec/`), authoring provenance & controls (`authoring/bme-276-ieeetmi-enhancing-brain-source-rec/`), and native Harbor 0.28.0 receipts (`synth/b-verify-jobs/bme-276-ieeetmi-enhancing-brain-source-rec-{oracle,nop}`).
- **Verdict**: **`ready_for_luna`** — **Score: 96 / 100** (0 real defects).

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2026`, venue `IEEE TMI`, DOI `10.1109/tmi.2025.3594724`, arXiv preprint v2 (`2411.00143v2`).
- **Full-Text Paper Artifacts on Disk**:
  - `paper.pdf`: Valid PDF 1.7, 13 pages, verified via `file` and `pdfinfo` (`Enhancing Brain Source Reconstruction by Initializing 3D Neural Networks with Physical Inverse Solutions`, Morik et al.).
  - `paper.txt`: `68,633` bytes (`1,835` lines), well above the `14,000` char requirement.
- **Official Upstream Repository**:
  - `upstream-repo/` exists locally at exact verified `git rev-parse HEAD` = `4545f5f50ab4e74ed6a87ea297cb952b88c0aead`, matching `seed_spec.json` `head_sha` and `PROVENANCE.md`.
  - `PROVENANCE.md` explicitly maps Paper Sections II-A, III-A–C, IV-A–D, V-A–G, VI-A, Appendices A–B, and Equations (1)–(13) to upstream files (`conditioning/EEG_forward_model.py`, `conditioning/utils.py`, `networks/unet.py`, `supervised_model.py`, `utils/data_utils.py`, `utils/metrics.py`, `evaluation_script.py`) and transparently documents the Round 1 switched-acquisition benchmark extensions.
- **Substantive Source-Code Integration on Critical Path**:
  - `environment/EEG_forward_model.py` directly embeds the vectorized block-weighted eLORETA solver (`inverse_filter`, from `conditioning/utils.py:mkfilt_eloreta_v2`) and the volumetric `EEGforward` forward/inverse gather-scatter operators (`forward_specific`, `pseudo_inv_specific`, `vector_to_volume`, `volume_to_vector` with high-side padding from `conditioning/EEG_forward_model.py`).
  - `environment/unet.py` directly preserves `QKVAttention` from upstream `networks/unet.py`, which the oracle executes inside `SpatialBlock.forward` to pool candidate spatial current maps.
  - `tests/head0.npz` (`(2, 61, 599, 3)`) and `tests/head1.npz` (`(2, 61, 531, 3)`) are extracted from the real prefetched dual-conductivity BEM head geometries (`fsaverage` and `OAS004`).
  - Runtime two-stage enforcement verified: Role B's `c2_standalone_bypass` fails cleanly (`0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Zero Paper/Author/Repo Leaks**: Automated case-insensitive regex grep across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/{test.sh,b_grader.py,b_worker.py}` returned **0 matches** for paper title, author surnames, venue, DOI, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
- **Zero Internal Environment Leaks**: **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) across the entire task directory.
- **Fixture & License Hygiene**:
  - `tests/head0.npz` and `tests/head1.npz` zip entries verified with fixed `(1980, 1, 1, 0, 0, 0)` timestamps and `0` extra bytes.
  - `tests/NOTICE` preserves upstream BSD-3/MIT attribution strictly outside `environment/` (never copied into the agent container).
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)
- **Authentic Biomedical Engineering Physics & Signal Processing**: Genuine volumetric EEG source imaging (ESI) on two real rotated 14 mm volumetric BEM head models (`N = 599`, `N = 531`; `M = 50..61` electrodes; dual skull-conductivity lead fields) with non-stationary cable reconnection switching (unmarked split `t_split ∈ {256, 288, 320, 352, 384}`), piecewise-constant amplifier gain mismatch, pre-gain reference fluctuations, post-gain spatial cable pickup, sparse transient contact faults, heteroscedastic channel noise, and unknown skull conductivity interpolation `λ ∈ [0, 1]`. Neither an offline stdin/stdout puzzle nor a generic black-box ML wrapper.
- **Container & Determinism**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically (`max_abs_diff = 0.000e+00` on session-0 repeat).
  - Resource budget stays well within limits: combined grader + worker peak RSS `1729.16 MiB <= 3072.00 MiB` (`<= 3 GiB`), worker wall time `80.225 s <= 510.0 s`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **No Algorithm Leakage & Non-Self-Fuzzable**: `CONTRACT.md` specifies the physical observation equations, coordinate/unit conventions, hard norm bounds (`0.05 <= ||Y||_F <= 4.0 nA·m`), exact metric definitions, and ceilings without leaking the inference recipe (neural-covariance-whitened exterior contrast mode split detection, robust conditional fault screening, 5-parameter profiled residual-Jacobian gauge-constrained Gauss-Newton updates, and `QKVAttention` map pooling).
- **Zero Cheating in Oracle**: `solution/solve.sh` only splices `/solution/EEG_forward_model.inc` and `/solution/unet.inc` below `# EDIT BELOW` in `/workspace/`. Neither `.inc` reads `/tests/`, accesses external files, or bypasses the two-stage pipeline.
- **Role B Discrimination Controls Verified on Disk (`authoring/.../b-controls/r1/`)**:
  - All **7 wrong controls** independently verified at `reward = 0.0`:
    1. `c1_nop` (`1/34` pass) — untouched starter.
    2. `c2_standalone_bypass` (`3/34` pass) — disguised pass-through rejected by `F1_two_stage_runtime_contract`.
    3. `c3_decoupled_static` (`9/34` pass; fails all 5 quantitative families `F2`–`F6`) — single-segment CAR + static Tikhonov MNE.
    4. `c4_strong_competent_baseline` (`9/34` pass; fails `F2`–`F6`) — segmented split detection + trimmed gain + MAD fault mask + top-2 SVD interference projection + Bayesian MMSE at `λ = 0.5`.
    5. `c4b_strong_em_fixed_lambda` (`9/34` pass; fails `F2`–`F6`) — full segmented alternating EM (`g`, `k`, faults, split) + Bayesian MMSE at fixed midpoint `λ = 0.5`.
    6. `c5_strong_em_no_pickup` (`9/34` pass; fails `F2`–`F6`) — full segmented alternating EM (`g`, `λ`, faults, split) removing reference only without cable pickup `k`.
    7. `c6_r0_winner` (`9/34` pass; fails `F2`–`F6`) — archived Round 0 `gpt-6.2-sol medium` winning solver fails all 25 quantitative ceilings cleanly in Round 1.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
Verified directly from Role B's Harbor 0.28.0 output artifacts (executed at `2026-12-31T09:33:06Z`–`09:35:19Z`, strictly after the final task edit at `09:20:52Z`):
- **Oracle Receipt** (`bme-276-ieeetmi-enhancing-brain-source-rec-oracle/bme-276-ieeetmi-enhancing-brain__dDRDMbT`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `34 / 34` checks pass across all 7 families (`F1`–`F7`), `worker_wall_sec = 80.225 s` (`<= 510.0 s`), `total_rss_mib = 1729.16 MiB` (`<= 3072.00 MiB`), `max_torch_threads = 2`, `repeat_max_abs_diff = 0.000e+00`.
  - **Fair Oracle Headroom**: Across all 25 continuous SLA checks (4 regimes + pooled × 5 metrics), headroom spans **+17.270%** (`Contact Peak`) to **+28.246%** (`Reference Transport`), with all 5 pooled axes tightly balanced between **+19.55%** and **+21.26%** (well above the `>= 15%` fairness requirement).
- **Nop Receipt** (`bme-276-ieeetmi-enhancing-brain-source-rec-nop/bme-276-ieeetmi-enhancing-brain__eanTtg3`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `1 / 34` pass (`F1_prefix_integrity` only; `33` failed).

---

## 6. Ground-Truth Spot-Check of Hidden Tests vs `CONTRACT.md` (PASS)
1. **Prefix Integrity Constants (`b_grader.py:21-40`)**: Independently hashed `environment/EEG_forward_model.py` (`3264` bytes through `# EDIT BELOW\n`, SHA-256 `e54dccef...705c`) and `environment/unet.py` (`1405` bytes, SHA-256 `0b33369c...4dc1`) — exact byte-for-byte match.
2. **Generative Acquisition Model & Session Bounds (`b_grader.py:52-74, 195-274`)**: Verified `B = 640`, stratified uniform draws for widths/norms/noise fractions, population `ddof=0` standard deviation for `s` and cable vector `k`, `L = (1 - λ) fields[0] + λ fields[1]`, pre-gain reference `g * (V + s R u)` + post-gain pickup `s C v k` + `noise * e + fault`, and all 8 session parameter tuples strictly inside `CONTRACT.md` ranges.
3. **Metric Formulas & All 25 Ceilings (`b_grader.py:42-48, 277-330`)**: Verified exact float64 formulas for Current, signed Direction chord error, 7-direction sliced Transport (mm), Peak, Clean Field, hard Frobenius norm bounds `[0.05, 4.0]`, inclusive `<=` checks with zero tolerance, and exact digit-for-digit match of all 25 ceilings against `CONTRACT.md`.
4. **Isolated Worker Runtime Guards (`b_worker.py`)**: Verified clean staging directory import, targeted `/tests` and `/logs` open audit hook without breaking OpenBLAS/PyTorch, exact `features is cond_result` identity check, single-call tracking, and pass-through rejection.

---

## Final Decision
Zero defects identified across provenance, authenticity, anonymity, fairness, discrimination, and Harbor 0.28.0 verification receipts. Approved as **`ready_for_luna`** with score **96 / 100**.
