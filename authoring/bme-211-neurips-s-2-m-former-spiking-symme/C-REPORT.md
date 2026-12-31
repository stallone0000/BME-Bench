# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

- **Task ID**: `bme-211-neurips-s-2-m-former-spiking-symme`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Audit Verdict**: `ready_for_luna`
- **Audit Score**: `94 / 100`
- **Blocking Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Status | Evidence |
| --- | --- | --- |
| Publication year in `(2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025, arXiv:2508.05164v2) |
| `paper.pdf` exists & valid PDF | PASS | Symlink to valid PDF 1.7, 28 pages, 1,166,564 bytes (`pdfinfo` verified) |
| `paper.txt` exists & `>= 14,000` chars | PASS | `101,144` bytes on disk |
| `upstream-repo/` exists & matches `head_sha` | PASS | Exact HEAD `cd851f1a0bcc44b797777e57798c00a2cb3f3400` matching `seed_spec.json` and `PROVENANCE.md` |
| `PROVENANCE.md` paper-to-repo crosswalk | PASS | Concrete section/equation-to-line crosswalk mapping §3.1/A.2 (`ChannelWisePLIFNode`), §3.3.3 (`SGCM`), §3.3.2 (`ConvModule`), §3.3.4 (`MPTM`), and §3.3 Fig 2 (`Branch_Block.forward`) in `model_zoo/S2MFormer.py` |
| Substantive upstream source integration on critical path | PASS | Directly audited `environment/circuit.py` against `upstream-repo/model_zoo/S2MFormer.py`: `Charge.neuronal_charge` (`ChannelWisePLIFNode`), `Gate.forward` (`SGCM`), `Local.forward` + `channel_shuffle` (`ConvModule`), `Guide.forward` (`MPTM`), `Coactivity.scaled_dot_product_attention_kv` (`MS_SSA`), and `DualBlock.forward` (`Branch_Block`) execute directly inside `DualBlock.observe()` on every scored recording; Role B verified `02_standalone_bypass == 0.0` (9/52) |

---

## 2. Day-1 Anonymity & Environment Hygiene Audit

- **Provenance Leak Scan** across `tasks/bme-211-neurips-s-2-m-former-spiking-symme/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **ZERO** leaks of paper title, author names (`Jiaqi Wang`, `Zhengyu Ma`, `Zhiguo Zhang`, etc.), venue (`NeurIPS`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo owner (`jackiewang9811`), model/module acronyms (`S2M-Former`, `Branchformer`, `SGCM`, `MPTM`, `ChannelWisePLIF`), or dataset names (`KUL`, `DTU`, `AV-GC-AAD`).
- **Host / Local Environment Leak Scan**:
  - **ZERO** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `version = "1.0"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]` block.
- **Task Tree Cleanliness**:
  - Zero stray files, zero `__pycache__`, zero external network calls.

---

## 3. Real-BME-Systems Authenticity Gate

- **Domain & Computational Authenticity**: PASS. Genuine wearable 64-channel auditory EEG signal-recovery + nonlinear spiking-decoder uncertainty-propagation task grounded in the upstream dual-branch spiking architecture (`DualBlock`). The receiver must jointly infer 4-bank asynchronous packet timing (`delta`), 8-state Markov electrode contact/electrolyte-bridge states (`S`), unlogged packet-by-packet analog front-end gains (`g`), recording-fixed non-uniform electrode pickup couplings (`u`), correlated per-bank motion pickup (`R`), 10-channel AR(2) cortical+ocular+mains sources (`X`), and 8 centered posterior cortical trajectories propagated through the frozen 4-step spiking `DualBlock.observe()` pipeline. Not an offline stdin/stdout JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Execution Constraints**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically on CPU.
  - Peak RSS verified at `700.0 MiB` (`<= 3072 MiB` budget) and end-to-end verification runtime at `83.8 s` (`7.16x` margin under `600 s`).
- **Oracle Integrity (`solution/solve.sh` + `solution/receiver.inc`)**:
  - `solve.sh` cleanly replaces code below `# Editable receiver starts here` in `/workspace/circuit.py`.
  - `receiver.inc` uses only the public `record` dictionary, touches no external paths or `/tests/`, and uses a fixed deterministic RNG seed (`163`) for paired posterior information-factor draws.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut / No Recipe Leakage**: PASS. `CONTRACT.md` specifies only the generative acquisition physics, interface/resource bounds, exact loss formulas, and acceptance ceilings, with zero hints or closed-form recipes for the coupled inverse solver. Non-convex discrete-continuous coupling prevents trivial self-fuzzing or convex KKT shortcuts.
- **Discrimination Matrix Verification** (independently cross-checked against `authoring/.../b-controls/r1/results/*/results.json`):
  - `01_nop`: `reward = 0.0` (`2/52`, fails 9/10 families)
  - `02_standalone_bypass`: `reward = 0.0` (`9/52`, caught by frozen prefix check + fails all 7 SLA families)
  - `03_decoupled_static`: `reward = 0.0` (`10/52`, fails all 7 SLA families)
  - `04_strong_competent_baseline` (rank-1 SVD + gain energy + offset search + HMM + 20-state Kalman RTS + diag-cov paths): `reward = 0.0` (`10/52`, fails all 7 SLA families across all 6 metrics; pooled `F=0.5341, M=0.2148, C=0.4472, E=0.2085, S=0.1233, U=0.7717`)
  - `05_round0_winner_strategy` (archived Round 0 exact banded AR(2)+HMM+offsets+Cholesky paths without front-end modeling): `reward = 0.0` (`10/52`, fails all 7 SLA families; pooled `F=0.6949, C=2.3205, U=16.0624`)
  - `06_strong_uniform_u_ablation` (full oracle minus per-electrode `u[c]` estimation): `reward = 0.0` (`10/52`, fails all 7 SLA families)
  - `07_strong_point_propagate_ablation` (full oracle `restore` + replicated zero-variance `propagate`): `reward = 0.0` (`45/52`, fails `S` in all 6 regimes + pooled `0.0481 > 0.0418`)

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps confirm both Harbor runs executed **after** all task and test files were finalized: latest task file `tests/workloads.py` mtime `1798700901` < oracle `1798701013` < nop `1798701063`):

- **Oracle (`bme-211-neurips-s-2-m-former-spiking-symme-oracle`, trial `bme-211-neurips-s-2-m-former-spi__eXwD3Zc`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `52/52` checks passed across all 10 families; `probes = 4.85 s (638.8 MiB)`, `scored_batch = 56.48 s (700.0 MiB)`, `instrument_eval = 22.47 s` (`83.8 s` total).
  - Minimum oracle headroom across all 42 continuous SLA comparisons: **`+16.77%`** (`intermittent_link_S`: `0.034957 <= 0.042000`), satisfying the `>= 15%` fair headroom requirement everywhere. Pooled headrooms: `F +28.2%`, `M +21.3%`, `C +26.5%`, `E +24.1%`, `S +19.5%`, `U +27.5%`.
- **Nop (`bme-211-neurips-s-2-m-former-spiking-symme-nop`, trial `bme-211-neurips-s-2-m-former-spi__bVTTyhq`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `2/52` passed (integrity checks only), `50/52` failed cleanly.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **42 Acceptance Ceilings (`tests/workloads.py` vs `CONTRACT.md`)**: Programmatically parsed and verified **42/42 exact match** across all 6 regimes and pooled SLAs, with inclusive unrounded upper-bound comparisons in `tests/verify.py`.
2. **Integrity & Frozen Circuit Evaluation (`tests/verify.py`)**: Verified `EXPECTED_RECEIVE_SHA256` (`d2ea4040...d0`) matches `environment/receive.py` exactly, `tests/frozen_circuit.py` is byte-identical to `environment/circuit.py`, and `_score_recording()` crops `[64, N-64)`, runs CPU `float32` `FrozenDualBlock.observe()`, casts taps to `float64` before averaging over the 8 paths, and computes `F/M` over all rows including guards/NaNs — matching `CONTRACT.md` verbatim.
3. **Minor Non-Blocking Observation (`g_probs` sampling in `tests/workloads.py:194-196`)**: For non-`low_gain` regimes, `p_low, p_high ~ U[0.20, 0.35]` allows `p_mid = 1 - p_low - p_high` to reach up to `0.60`; in 7 of 60 scored recordings `p_mid` falls in `[0.551, 0.584]` vs the stated `[0.15, 0.55]` bound in `CONTRACT.md`. Because `0.584` is `< 1` binomial SD from `0.55` over 192 packet-bank draws, adds `~0.002` nats KL divergence at most, and increases the fraction of nominal `1.0x` gain packets (making those 7 recordings slightly easier rather than harder), this creates zero fairness or scoring defect (`-2` audit score note only; non-blocking). Also noted identical `strengths` branches in `_make_leadfield(asym_bridges=...)` (benign; regime asymmetry is driven by the skewed `pi` prior).

---

## 7. Final Decision

All iron-law paper/repo grounding, real-BME-systems authenticity, anonymity, fairness, anti-shortcut, baseline discrimination (including Round 0 winner rejection), and native Harbor 0.28.0 receipt checks pass with zero blocking defects. Approved as **`ready_for_luna`** (`score = 94`).
