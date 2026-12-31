# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-312-ieeetmi-patient-adaptive-echocardi`)

- **Task ID**: `bme-312-ieeetmi-patient-adaptive-echocardi`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (CPU-only offline evaluation, `gpus = 0`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 blocking defects)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Verified Evidence | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json`: `pub_year = 2026` (*Patient-Adaptive Echocardiography using Cognitive Ultrasound*, IEEE TMI, DOI `10.1109/tmi.2026.3691009`, arXiv `2508.08782v2`, 4 May 2026) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | Exists (`authoring/.../paper.txt` -> prefetched file), **72,308 chars** | PASS |
| Valid `paper.pdf` | Exists (`authoring/.../paper.pdf` -> prefetched file), **8,058,708 bytes**, valid `%PDF-1.7` header | PASS |
| `PROVENANCE.md` mapping | Maps Paper Sections I, II-A (1–2), II-B (3–7), III-A (8–9), III-B (10–14), IV-A–V, Fig. 2, Table I, and Algorithm 1 directly to `ulsa/{transmit_time,active_sampling_temporal,agent,buffer,entropy,selection,metrics}.py` and `benchmarking_scripts/eval_echonet_dynamic.py` | PASS |
| Official `upstream-repo/` & exact SHA | Exists at `authoring/.../upstream-repo` (`https://github.com/tue-bmd/ulsa`), `git rev-parse HEAD` == **`5f57aba668eb34054b8ced817c666b7d18a51ca2`** (exact match with `seed_spec.json`) | PASS |
| Substantive critical-path integration | `environment/agent.py` (`AgentState`, `beliefs_to_recovered_frame`, `recover`, `hard_projection`, `Scanner`), `environment/buffer.py` (`FrameBuffer`, `fifo_shift`), `environment/entropy.py` (`pairwise_pixel_gaussian_error`, `pixelwise_entropy`), and `environment/selection.py` (`line_variance`) are directly adapted from `upstream-repo/ulsa/` and invoked on every step by `tests/run_verifier.py`. Fixed-file SHA-256 checks + pre/post-import anti-monkey-patch identity checks enforce execution through the upstream loop (`c2_standalone_bypass = 0.0`) | PASS |

---

## 2. Day-1 Anonymity, Provenance Hygiene & `task.toml` Check (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `task.toml`, `environment/**`):
  - **0 matches** for target paper title, author names (`van Nierop`, `Nolan`, `Stevens`, `van Sloun`), venue (`IEEE`, `TMI`), DOI (`10.1109`, `3691009`), arXiv/bioRxiv ID (`2508.08782`), GitHub/GitLab URLs, repo/package names (`tue-bmd`, `ulsa`, `echonet`, `zea`).
  - *Non-blocking cosmetic note*: `environment/agent.py` line 21 retains a verbatim upstream inline comment mentioning a cited prior method (`SeqDiff`), which is not the target paper's title/authors/venue/DOI/arXiv/repo and does not leak provenance.
- **Local / infrastructure leak scan** (entire `tasks/bme-312-ieeetmi-patient-adaptive-echocardi/` tree):
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **0 symlinks** and **0 binary archives** inside `tasks/bme-312-ieeetmi-patient-adaptive-echocardi/`.
- **`task.toml` audit**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
  - Confirmed **no `[verifier.environment]`** block.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & runtime** (`environment/Dockerfile`):
  - Authorized base image: `FROM bmebench-base-imaging-gpu:arm64`.
  - Preserves default `root` user (no `USER` switch).
  - Sets deterministic 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`).
  - CPU-only offline execution consistently specified across `instruction.md`, `CONTRACT.md`, and `task.toml` (`gpus = 0`; no `docker-compose.yaml` needed).
  - Verified peak RSS is **`491.89 MiB`** (`<= 3072 MiB` / 3 GiB ceiling) and runtime is **`63.241 s`** (`9.5×` under `600 s` timeout), 100% offline and bitwise deterministic.
- **Authentic biomedical engineering computation**:
  - Closed-loop active focused-transmit polar B-mode echocardiography on a `96×96` sector (`150 mm` depth, `[-45°, +45°]` steering angle, 12 focused lines per 25 ms frame consistent with 1540 m/s acoustic time-of-flight allocation of 2.34 ms / 2.4 ms).
  - Couples causal 3-frame temporal particle inference (`FrameBuffer`), Gaussian-mixture pixelwise entropy feedback (`pixelwise_entropy`), hard measurement projection including exact zeros (`hard_projection`), deformable cardiac wall mechanics, leaflet dynamics, probe drift, acoustic shadowing, gain/TGC drift, and material-coordinate speckle decorrelation with coverage-constrained adaptive transmit selection.
  - Not a JSONL stdin/stdout puzzle and not a generic black-box ML wrapper.

---

## 4. Anti-Shortcut, Fairness, Headroom & Baseline Discrimination (PASS)

- **Anti-shortcut & no recipe leak**:
  - `CONTRACT.md` defines geometry, timing, interfaces, invariants, exact loss formulas, and ceilings without leaking the oracle's DCT deformable basis, Gauss-Newton IRLS solver, or dynamic-programming selector recipe.
  - `solution/solve.sh` only copies `/solution/{perception,selection}.py` into `/workspace/`. Both solution files are clean, general physics/optimization implementations (73 and 37 lines) with zero `/tests/` access, zero monkey-patching, and zero external data.
- **Ground-truth spot-check (`tests/run_verifier.py` vs. `environment/CONTRACT.md`)**:
  1. **Local bias (`run_verifier.py:249-250`)**: `scipy.ndimage.uniform_filter(E[ti], size=5, mode="nearest")` matches `CONTRACT.md`'s centered 5×5 arithmetic mean with edge clamping (with multiplicity) and division by 25 exactly.
  2. **Missed detail (`run_verifier.py:254-264`)**: Evaluates `t=2..18` (`ti=1..17`, excluding prescribed `t=1` batch), computes `D = np.gradient(Xt, axis=1)` (exact 1st-order one-sided differences at `j=0, 95` and centered `(X[r,j+1]-X[r,j-1])/2` on interior columns), handles zero denominator as `0.0`, and averages frame losses. Exact match to `CONTRACT.md`.
  3. **Motion loss & group pooling (`run_verifier.py:244-246, 273-280`)**: Sets `E` at `t=0` to zero via `E_prev = concat([zeros((1,96,96)), E[:-1]])` so `t=1` uses `E[1] - 0`; because every cine has identical pixel counts (`18×96×96`, `18×96×95`, `18×96×84`), averaging per-cine mean squares before a single outer `sqrt` (losses 1–4) and averaging per-cine unmeasured interval means (loss 6) is algebraically identical to exact pooled evaluation.
  4. **Contract invariants & SHA-256 locks (`run_verifier.py:22-28, 70-217`)**: All 5 fixed workspace file SHA-256 digests in `EXPECTED_FIXED_SHA256` verified identical to files on disk. Read-only inputs, float64 `[0,1]` shape `(4,96,96,3)`, exact temporal history alignment, exact observed-value fidelity (including exact zeros), `max_dist <= 7` on all `t=1..18` (including `t=18`), cross-case determinism (`A -> B -> A`), and zero-lookahead prefix causality (`t=1..9`) all derive directly from `CONTRACT.md`.
- **Oracle headroom (`>= 15%` required across all continuous metrics)**:
  - Pooled headroom: Image **+33.13%**, Detail **+40.24%**, Motion **+35.22%**, Local bias **+22.70%**, Missed detail **+19.49%**, Interval **+30.87%**.
  - Worst-regime headroom (across all 12 hidden regimes × 6 metrics): minimum is **+20.78%** (`missed_detail` in `R07_acoustic_shadow`, `0.381856 / 0.482`) and **+20.94%** (`local_bias` in `R09_speckle_decorrelation`, `0.014310 / 0.0181`). Zero flaky timing microbenchmarks.
- **Discrimination controls verified in `authoring/.../b-controls/logs/`**:
  - `c1_nop`: `9/140` pass -> **`reward = 0.0`**
  - `c2_standalone_bypass`: `8/9` pass (anti-monkey-patch hook) -> **`reward = 0.0`**
  - `c3_static_decoupled`: `76/141` pass -> **`reward = 0.0`**
  - `c4_strong_competent_baseline` (2D translation + photometric + residual + calibrated particles + DP selector): `92/141` pass (fails 5/6 pooled SLAs) -> **`reward = 0.0`**
  - `c4b_affine_baseline` (6-DOF global affine + photometric + residual + calibrated particles + DP selector): `115/141` pass (fails 5/6 pooled SLAs) -> **`reward = 0.0`**
  - `c5_decoupled_selector_ablation` (non-rigid perception + static uniform transmit grid): `95/141` pass (fails 5/6 pooled SLAs) -> **`reward = 0.0`**
  - Independent blind prototype (`blind_proto_sanity`): `141/141` pass -> **`reward = 1.0`** (confirms contract solvability without solution inspection).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (NO Redundant Re-Run)

| Run | Trial Directory | `reward.txt` | `exception_info` | Checks Passed | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-oracle/bme-312-ieeetmi-patient-adaptive__i6SBGwr` | **`1.0`** | `null` | **141 / 141** (all 16 families, 48 hidden cines) | `63.241 s` | `491.89 MiB` |
| **NOP** | `synth/b-verify-jobs/bme-312-ieeetmi-patient-adaptive-echocardi-nop/bme-312-ieeetmi-patient-adaptive__G2pVPTh` | **`0.0`** | `null` | **9 / 140** (131 failed) | `0.723 s` | `141.07 MiB` |

All receipts are complete, consistent, and verified directly on disk.

---

## 6. Final Decision

Zero blocking defects found. All hard-reject gates (2026 full-text paper & official repo grounding, critical-path upstream integration, Day-1 anonymity, real-BME-systems authenticity, 100% contract fairness with `>= 19.49%` headroom, strong multi-baseline discrimination, and verified Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) are cleanly satisfied. **Approved: `ready_for_luna` (score: 96).**
