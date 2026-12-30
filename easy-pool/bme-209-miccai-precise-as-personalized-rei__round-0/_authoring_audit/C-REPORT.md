# Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-209-miccai-precise-as-personalized-rei`
- **Theme / Stack**: `T10_TDST` / `physics-robotics`
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **94 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json` (`pub_year = 2025`, MICCAI 2025, arXiv:2509.02898v1, 2 Sep 2025) |
| Full-text `paper.txt` (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` exists (`28,177` bytes; verified full text) |
| Valid `paper.pdf` on disk | **PASS** | `authoring/.../paper.pdf` exists (valid PDF 1.5, 11 pages, `830,307` bytes) |
| `PROVENANCE.md` Section/Eq -> Repo mapping | **PASS** | Maps §3 Fig. 1 / Eq. (1)–(3), §3.1–3.3, §4.1–4.3 to `afa/classifiers/proto_as_sim_former.py`, `afa/classifiers/proto_as_net.py`, `afa/environments/as_tom_sim_env.py`, `afa/utils.py`, `afa/agents/AS_Tom_DDQN_agent.py`, and `afa/classifiers/checkpoints/proto_as_sim_former.pth` |
| Official `upstream-repo/` + exact `head_sha` | **PASS** | `git rev-parse HEAD` = `23cef2330859f0871284d0b46dd4a7b0bf69974d` (matches `seed_spec.json` and `PROVENANCE.md`) |
| Substantive source-code & checkpoint integration | **PASS** | `environment/afa/reader.py` preserves the upstream 6-layer, 8-head Transformer `StudyReader` (`PreNorm`, `Attention`, `FeedForward`, `Transformer`) and loads all 302,291 float32 weights from `frozen.npy` (SHA-256 `5f5d5fa7e072a9e2ba15518bf63ceb19d914292b9fa5ab53510492008dd1676e`, derived from `proto_as_sim_former.pth` SHA-256 `04f7de7e5ab8a60973386d0096fb5571026a0fd6fbfd165c24c8aff673700dbe`). Role A's `parity.log` confirms `max_abs = 0` across all 15,000 states against the upstream checkpoint; Role B's `2_standalone_bypass` scores `0.0` (caught by submodule forward hooks, counterfactual `+1.25` bias perturbation, and exact `5e-5` readout tolerance). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

| Check | Status | Verified Evidence |
|---|---|---|
| Paper title / authors / venue / DOI / arXiv / GitHub / GitLab / URLs | **PASS** | Case-insensitive regex scan across all files in `tasks/bme-209-miccai-precise-as-personalized-rei/` (including `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`, and `strings` on `afa/frozen.npy`): **0 leaks** (only false-positive substring match was `UBC` inside identifier `reader_is_subclass` in `tests/`). |
| Local usernames / hostnames / internal paths / mirrors | **PASS** | Zero matches for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`. |
| `task.toml` hygiene | **PASS** | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`. |

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: The submission repairs missing-key self-attention masking and batched partial-study inference on the actual frozen upstream PyTorch echocardiography Transformer (`StudyReader`, 4 cardiac ultrasound views PLAX1/PLAX2/PSAX1/PSAX2, 40 prototype similarities, 625 partial-study states), computes exact non-stationary Bayesian filtering across 18,321 ordered acquisition histories under drifting acoustic windows and probe-switching durations, and synthesizes a multi-population minimax active feature acquisition and stopping/referral controller under hard per-population FN/FP clinical safety guards and scan deadlines. It is neither an offline JSONL puzzle nor a generic `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and 2-thread limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and copies only the clean workspace files.
  - 100% offline deterministic CPU execution (`gpus = 0`, no `docker-compose.yaml` needed).
  - Peak RSS: `687.57 MiB` (`<= 3072 MiB` limit).
  - Full verification runtime: `5.7964 s` (`103.5x` headroom under the `600 s` verifier timeout).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **No Algorithm Leakage**: `CONTRACT.md` specifies interfaces, conditional probability laws, masking semantics, history ordering, safety guards, and scoring formulas without leaking solution algorithms (no mention of sequence-form LP, column generation, realization plans, or Bellman dual pricing).
- **100% Fair Contract Alignment**: Every verifier check in `tests/verify.py` and `tests/worker.py` (frozen file SHA-256s, `attention_mask` contract, inherited `StudyReader` forward path, `5e-5` float32 readout tolerance, `1e-13 + 1e-7*|ref|` joint tolerance, exact `0.0` forbidden actions including hypothetical rows, input/logit immutability, determinism replay `<= 1e-12`, `3 GiB` RAM, and unrounded `1.000` mean / `1.018` profile caps) is explicitly derivable from `instruction.md` and `environment/CONTRACT.md`.
- **Clean Oracle Headroom (`>= 15%`)**:
  - Col 0 (`E[|D - Y|]`): mean `0.809865` (**19.01%** headroom), max profile `0.810000` (**20.43%** headroom)
  - Col 1 (`P(D < 2 | Y = 2)`): mean `0.808841` (**19.12%** headroom), max profile `0.810000` (**20.43%** headroom)
  - Col 2 (`P(R)`): mean `0.810000` (**19.00%** headroom), max profile `0.810000` (**20.43%** headroom)
  - Col 3 (`E[T + 1.5 max(0, T - regular)]`): mean `0.810000` (**19.00%** headroom), max profile `0.810000` (**20.43%** headroom)
- **Verified Discrimination (`b-controls/logs/`)**: All 6 non-oracle controls fail `reward = 0.0` across 7–9/9 hidden families:
  - `1_nop`: `0.0` (`3/26` passed, 9/9 families failed)
  - `2_standalone_bypass`: `0.0` (`13/26` passed, 8/9 families failed)
  - `3_decoupled_static` (fixed-order `1->2->3->4` minimax LP): `0.0` (`11/26` passed, 7/9 families failed; Col 2 `2.0574`, Col 3 `1.3496`)
  - `4_strong_det_subg` (exact reader/joint/safety + 40-step exponentiated-gradient Bellman DP): `0.0` (`11/26` passed, 7/9 families failed; Col 3 `1.0961`)
  - `5_strong_avg_pop` (exact reader/joint/safety + randomized LP minimizing average across populations): `0.0` (`13/26` passed, 7/9 families failed; Col 2 `1.1966`)
  - `6_strong_rh_2step` (exact reader/joint/safety + 2-step receding-horizon lookahead with 40-step dual tuning): `0.0` (`11/26` passed, 7/9 families failed; Col 3 `1.0889`)
- **Clean Oracle Solution**: `solution/solve.sh` only copies `study.py` and `exam.py` into `/workspace/afa/`. Neither file reads `/tests/`, caches hidden profiles, or bypasses `StudyReader`.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

| Receipt | Path | `reward.txt` | `exception_info` | Cases Passed | Key Metrics |
|---|---|---:|---|---:|---|
| **Oracle** | `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-209-miccai-precise-as-personalized-rei-oracle/bme-209-miccai-precise-as-person__sgdTyWL/` | **`1.0`** | `null` | **26 / 26** (9/9 families) | `col_means = [0.809865, 0.808841, 0.81, 0.81]`, `worker = 3.852s`, `verify = 5.7964s`, `peak_rss = 687.57 MiB` |
| **Nop** | `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-209-miccai-precise-as-personalized-rei-nop/bme-209-miccai-precise-as-person__YucMZHq/` | **`0.0`** | `null` | **3 / 26** (0/9 families) | `worker = 1.1528s`, `verify = 2.9954s`, `peak_rss = 504.3 MiB` |

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **`Reader.attention_mask(mask_idx)` (`tests/worker.py` vs `CONTRACT.md` & upstream `proto_as_sim_former.py`)**:
   - `_expected_mask` constructs `present[:, 0] = True` (CLS) and `present[:, 1:] = ~mask_idx.bool()`, yielding `allowed = (~present[:, :, None]) | present[:, None, :]` expanded to `(B, 8, 5, 5)`. Matches `CONTRACT.md` ("Present queries can attend to all and only present keys, including themselves. Absent queries have all keys enabled.") and upstream `ProtoASSimFormer.forward` (`row_mask | (~col_mask)`) identically.
2. **Ordered History Tree & Safety Guards (`tests/verify.py` vs `CONTRACT.md`)**:
   - `build_history_tree()` enumerates all `1 + 20 + 300 + 3000 + 15000 = 18,321` non-repeating ordered histories sorted by length then lexicographically `(action, code)`.
   - `compute_reference_joint_and_times()` applies `einsum("gyw,ywk,kwv->kgyv", j_cur, emit[d,p,slot], move[d,p,slot])`, storing post-transition window `v` and accumulating exact `seconds` without rounding.
   - `compute_allowed_and_grades()` computes release grades via float32 `np.argmax` (smallest index on ties), checks `has_usable` (`k < 4`), enforces per-population worst-case posterior bounds (`<= 0.16` for grades 0/1, `<= 0.20` for grade 2), forbids root termination, allows referral at any positive depth (including hypothetical over-time rows), and blocks acquisitions where `times + max_k(seconds) > limit + 1e-9`. Exact match with `CONTRACT.md`.
3. **Policy Evaluation Formulas (`tests/verify.py` `evaluate_policy` vs `CONTRACT.md`)**:
   - Separately propagates policy reach `x[child] = x[idx] * pol[idx, slot+1]` and combines with exogenous joint probabilities `q = joint.sum(-1)` to compute exact expectations for `E[|D - Y|]` (referral contributes 0), `P(D < 2 | Y = 2)` (normalized by `prior[:, 2, :].sum(-1)`), `P(R)`, and `E[T + 1.5 max(0, T - regular)]` over `w_rel + w_ref`. Exact match with `CONTRACT.md`.

---

## 7. Final Recommendation

All hard gates pass with zero defects, authentic upstream PyTorch model integration, strong multi-regime discrimination, verified native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`), and clean anonymity. Approved as **`ready_for_luna`** with score **94**.
