# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-209-miccai-precise-as-personalized-rei`
- **Theme / Stack**: `T10_TDST` / `physics-robotics`
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)

- **Publication Year & Paper Artifacts**:
  - `seed_spec.json` confirms `pub_year = 2025` (MICCAI 2025, `arXiv:2509.02898v1`, `repo_url = https://github.com/armin-saadat/precise-as`, `head_sha = 23cef2330859f0871284d0b46dd4a7b0bf69974d`).
  - `authoring/bme-209-miccai-precise-as-personalized-rei/paper.txt` exists on disk (**28,177 bytes** $\ge 14,000$ chars).
  - `authoring/bme-209-miccai-precise-as-personalized-rei/paper.pdf` exists on disk (**830,307 bytes**, valid `%PDF-1.5` document with valid `%%EOF` trailer).
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Maps concrete paper sections, figures, tables, and equations (§3 Fig. 1 & Eq. 1, §3.1, §3.2 Eqs. 2–3, §3.3, §4.1–§4.3 Tables 1–2 & Figs. 2–3) to exact upstream repo modules (`proto_as_net.py`, `as_tom_sim_dataset.py`, `proto_as_sim_former.py`, `as_tom_sim_env.py`, `engine.py`, `AS_Tom_DDQN_agent.py`, `DDQN_agent.py`, `utils.py`, `checkpoints/proto_as_sim_former.pth`).
  - Transparently distinguishes upstream code/weights from Round 0–2 synthetic benchmark extensions.
- **Official Upstream Repository & Critical-Path Integration**:
  - `upstream-repo/` resolves to verified local `HEAD` `23cef2330859f0871284d0b46dd4a7b0bf69974d`.
  - `environment/afa/environment.py` is byte-identical (`diff -u` empty) to upstream `afa/environments/environment.py`.
  - `environment/afa/reader.py` preserves upstream `ProtoASSimFormer` (6-layer, 8-head, `d_model=64`, `d_mlp=256` masked Transformer with CLS token & positional embeddings) and loads exact serialized weights from upstream `proto_as_sim_former.pth` (upstream SHA-256 `04f7de7e...`, flattened float32 `afa/frozen.npy` SHA-256 `5f5d5fa7...`).
  - Critical-path enforcement confirmed: `standalone_bypass` fails with `0.0` (44/91; 0 forward hook activations across all 4 registered PyTorch modules + perturbed-bias failure).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Automated Full-Task Leak Scan**: Case-insensitive regex scan across all files under `tasks/bme-209-miccai-precise-as-personalized-rei/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) and `strings` scan on binary `environment/afa/frozen.npy` returned **0 matches** for:
  - Paper title, authors, venue (`MICCAI`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, and upstream identifiers (`precise-as`, `proto_as`, `as_tom`, `tom_sim`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task Metadata (`task.toml`)**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `[verifier] timeout_sec = 600.0`, `[environment] cpus = 2, memory_mb = 4096, storage_mb = 8192, gpus = 0`, and **no `[verifier.environment]`** block.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**:
  - Executes genuine masked multi-view echocardiography inference through the frozen upstream 6-layer aortic-stenosis Transformer (`StudyReader` + `frozen.npy`) over the 625-state acquisition lattice, audited by PyTorch forward hooks (`to_patch_embedding`, `transformer`, `transformer.layers[0][0].fn`, `mlp_head`) and a separate `+1.25` bias-perturbed instance.
  - Solves a tightly coupled biomedical acquisition-control system: non-Markovian ultrasound probe/site thermal loading & exponential cooling (`H`, `L[1]`, `L[2]`), automatic transmission gain (`energy * gain`), persistent acoustic coupling-layer disruption (`M`, `relapse`), continuous motion-susceptibility `z in [0,1]` Bernstein contact-loss & window-drift dynamics, delayed serial FIFO feature-processor report visibility with timing-based code exclusion, worst-case continuous-`z` clinical posterior release safety, depth-indexed prospective exposure safety across all visible histories, and multi-population minimax service optimization.
- **Container, Resources & Determinism**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU hygiene (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically (`0.0` replay drift on Profiles 0 and 7).
  - Oracle peak resident memory is **766.42 MiB** (well within `<= 3072 MiB` / `3 GiB`), candidate wall time is **17.99 s** (`540 s` limit), and total verifier wall time is **33.23 s** (`600 s` timeout, **18.1×** margin).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-Triviality & Zero Recipe Leakage**:
  - Not self-fuzzable and not a self-certifiable convex KKT toy: requires exact neural inference, exact degree-9 polynomial probability integration, semi-infinite continuous-`z` certification, and causal randomized sequence-form policy synthesis across 18,321 ordered histories and 3 unobserved patient populations.
  - `environment/CONTRACT.md` specifies all dynamics, visibility semantics, tolerances, and binary limits cleanly without leaking solution algorithms (no mention of sequence-form LP, Dinkelbach updates, Bernstein subdivision, Chebyshev-Lobatto quadrature, or cutting planes).
- **Solution Integrity**:
  - Inspected `solution/solve.sh`, `solution/study.py`, and `solution/exam.py`: zero access to `/tests/` or hidden artifacts; solves completely from first principles via exact Bernstein elevation, convex-hull subdivision, and sequence-form cutting-plane LP.
- **Wrong-Control Discrimination (5 Controls Verified in `b-controls/logs_*`)**:
  - `nop`: `0.0` (2/3, `NotImplementedError`).
  - `standalone_bypass`: `0.0` (44/91; hook counts = 0, failed reader/joint/service).
  - `decoupled_meanz`: `0.0` (46/91; failed joint, release safety, exposure safety, service).
  - `strong_tuned_dp` (genuinely competent, 100%-constraint-compliant 12-round Lagrangian-tuned deterministic multi-step VOI DP passing Families 1–6 **69/69**): `0.0` (85/91; fails 5 of 6 regimes and pooled Col 2 = `1.0896 > 1.000`).
  - `r1_winner` (Round 1 winning `gpt-6.2-sol medium` strategy): `0.0` (50/91; fails 5 families including joint, barriers, release safety, prospective exposure safety, and Regime 0 Col 3 = `1.0693 > 1.018`).
- **Oracle Fair Headroom**:
  - Pooled means (`<= 1.000`): Col 0 `0.8196` (**18.04%**), Col 1 `0.7731` (**22.69%**), Col 2 `0.8196` (**18.04%**), Col 3 `0.8196` (**18.04%**).
  - Worst 2-profile regime (`<= 1.018`): `0.8200–0.8201` across all 4 columns (**19.44%–19.45%** headroom). All continuous axes comfortably exceed the `>= 15%` fairness requirement.

---

## 5. Ground-Truth Verifier Spot-Check vs `CONTRACT.md` (PASS)

Audited 4 tricky hidden assertions in `tests/ref_engine.py` and `tests/run_verify.py` directly against `environment/CONTRACT.md`:
1. **Masked Attention Pattern (`expected_attention_mask`)**: Prepends always-present CLS at index 0; `allowed = (~present.unsqueeze(2)) | present.unsqueeze(1)` ensures present queries attend strictly to present keys and absent queries have all keys enabled, matching `StudyReader` (`dots.masked_fill(attn_mask == 0, float('-inf'))`) and `CONTRACT.md` verbatim.
2. **Exact Degree-$\le 9$ Continuous-$z$ Prospective Exposure Safety (`evaluate_prospective_exposure`)**: At depth $d \in \{1,2,3\}$, evidence density $f(h,z)$ has degree $1 + 2d$ and backward exposure expectation $W(h,z)$ has degree $2(4-d)$, so $f \cdot W$ has exact degree $9$. Representing both on 10 Chebyshev-Lobatto nodes and certifying $N_g(z) - (\text{reserve}[d-1] + 10^{-7}) D_g(z) \le 0$ over $z \in [0,1]$ via Bernstein convex-hull prefilter + exact `chebder`/`chebroots` root-finding eliminates grid-discretization blind spots and matches `CONTRACT.md` algebraically.
3. **FIFO Queue, Zero-Length Jobs & Group-Wide Barrier Propagation (`compute_profile_reference`)**: For `k != 4`, `F' = max(F, t') + lag[j] + extra[j, k]` (so zero-length jobs on Regime 5 still queue behind prior work); visibility checks `job_fin <= t + 1e-9`; row-level acquisition barriers (`t' <= limit + 1e-9` and `H' + max(L1', L2') <= 1 + 1e-9` for all 5 outcomes) are propagated across each visible history equivalence class and enforced as exact `0.0` on raw policy entries, matching `CONTRACT.md`.
4. **Worst-Case Continuous-$z$ Release Safety & Tie-Break**: Uses `np.argmax` on exact float32 readout (smallest index on ties) and enforces $P(y=2\mid h,g,z) \le 0.16 + 10^{-10}$ (for $D \in \{0,1\}$) and $P(y=0\mid h,g,z) \le 0.20 + 10^{-10}$ (for $D=2$) across all $(g, z \in [0,1])$ with exact `0.0` required on unsafe rows.

---

## 6. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)

Inspected Role B's native Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness & Checksum Match**: Both runs share identical `task_checksum = fb1ff941ac7616cbdf4badcacfd7ef4b721b938c27399189e17fa90ff07ce017` and completed at `18:48:37` (oracle) and `18:49:04` (nop), strictly after the final task/verifier write (`18:47:34`).
- **`bme-209-miccai-precise-as-personalized-rei-oracle`**:
  - `verifier/reward.txt` = `1.0`; `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **91 / 91 passed** across all 7 families in `33.227s` (`candidate_wall_sec = 17.985s`, `candidate_peak_rss_mib = 766.42 MiB`).
- **`bme-209-miccai-precise-as-personalized-rei-nop`**:
  - `verifier/reward.txt` = `0.0`; `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **2 / 3 passed** (`candidate_execution_clean` failed with `NotImplementedError: ordered evidence after window drift`) in `2.611s`.

---

## Verdict

All hard gates pass with zero defects. Approved as **`ready_for_luna`** (score **97 / 100**).
