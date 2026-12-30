# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-230-naturemethod-squidiff-predicting-c` (Round 2)

**Verdict**: **`ready_for_luna`** | **Score**: **`97 / 100`** | **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025` or `2026`) | `seed_spec.json`: `pub_year = 2025`, *Nature Methods* (`10.1038/s41592-025-02877-y`) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `paper.txt`: `101,231` bytes (full Squidiff manuscript, He et al.) | PASS |
| Valid `paper.pdf` | `paper.pdf`: `29,097,569` bytes, valid PDF 1.5, 32 pages (`file -L` & `pdfinfo` verified) | PASS |
| `PROVENANCE.md` mapping | Maps Paper Figs. 1A–G, 2A–F, 4E–I & Methods pp. 19–21 Eq. (1) to `Squidiff/diffusion.py` (lines 527, 578), `Squidiff/MLPModel.py` (lines 79, 167), `Squidiff/nn.py`, `Squidiff/respace.py`, `sample_squidiff.py`, `Squidiff/scrna_datasets.py`; clearly separates Round 1 & Round 2 synthetic assay extensions | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD` = `abdfc27d84947dcccd745d1067c0840a41d32eb8`, exact match to `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive source integration on critical path | `environment/network.py` and `environment/diffusion.py` directly integrate upstream `timestep_embedding`, `MLPBlock`, `TimestepEmbedSequential`, `MLPModel`, `EncoderMLPModel`, `GaussianDiffusion` (`p_mean_variance`, `_predict_xstart_from_eps`, `_predict_eps_from_xstart`, `ddim_sample`, `ddim_reverse_sample`) with 50 trained parameter tensors in `frozen.npz`; `2_standalone_bypass` scores `0.0` (`9/63` checks, failing all 9 `anti_bypass` call-path checks and all 6 regimes / 5 pooled axes) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible provenance scan** (`instruction.md`, `task.toml`, `environment/**`): Extended case-insensitive regex grep for paper title, `squidiff`/`squid`, author surnames (`he`/`siyu`/`zhu`/`tavakol`/`azizilab`), venue (`nature`/`naturemethod`), DOI, bioRxiv/arXiv, GitHub/GitLab URLs, HTTP/HTTPS links, and task ID returned **0 matches**.
- **Infrastructure & mirror leak scan** (entire `tasks/bme-230-naturemethod-squidiff-predicting-c/`): Regex grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **Binary metadata (`frozen.npz`)**: Contains 50 standard PyTorch tensor `.npy` entries (`encoder.fc1.weight.npy`, etc.) and empty ZIP comment (`b''`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]`.
- **`PUBLIC-HANDOFF.md` SHA-256 verification**: All 9 blind-surface file digests verified exact match on disk.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic computational & systems biology pipeline**: Combines the upstream single-cell transcriptomic diffusion architecture (semantic encoding of paired start/finish anchors, deterministic DDIM inversion across indices `0..11`, and conditional DDIM reconstruction across indices `12..0` for 11 maturation phases over 24 genes) with a non-factorized 3-chamber recirculating perfusion plate HMM featuring visit-specific chamber flow order `order[t]`, irreversible finite medium supply `Q`, dual-color valve residue (`h = s_m mod 2`), split-cartridge unknown bijections $(\pi, \rho)$ across a service break `cut`, volume-dependent optical continuity assay `seal`, per-well cumulative `meter` readings, and exact plate-wide `balance`.
- **Container & offline determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, preserves default `root` user, pins BLAS/OMP/Torch threads to `2`, copies unmodified reference copies to `/opt/panel/`, and runs 100% offline on CPU (`gpus = 0`).
  - Peak worker RSS is `837.5 MiB` (well within the `2048 MiB` worker limit and `<= 3 GiB` total budget).
  - Bitwise deterministic replay verified on `R3_reversing_flow_uptake` (`profiles`, `cell`, `capture` all bitwise identical).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Gate

- **Non-shortcuttable & non-leaking contract**: `CONTRACT.md` specifies the complete generative/observation law, dtypes, tolerances, and proper scoring rules without leaking algorithmic recipes (such as chain-contracted 3-chamber tensor transport, parity-batched BLAS valve/residue kernels, or pruned sparse-frontier `(mask_pi, mask_rho, sum_D)` DP).
- **100% Fairness & Headroom**:
  - Every tested invariant, tolerance (`0.0002` atlas max abs error, `1e-12` probability endpoint tolerance, `1e-5` simplex/meter/balance tolerance), proper loss formula, and threshold (`1.20` pooled, `1.24` per-regime) is explicitly stated in `instruction.md` and `environment/CONTRACT.md`.
  - Oracle achieves `1.000000` across all 5 axes (`Expression`, `Phase`, `Activity`, `Capture`, `State`) and all 6 regimes (`16.7%` relative / `20.0%` ratio headroom pooled; `19.4%` relative / `24.0%` ratio headroom per regime; both `>= 15%`).
  - Runtime headroom: worker wall `33.79 s / 400 s` (`11.84x`), total verify wall `67.56 s / 600 s` (`8.88x`), zero host-load microbenchmarks.
- **Wrong-Control Discrimination (`7/7` verified in `b-controls/results_r2/summary.json`)**:
  - `1_nop`: `0.0` (`5/6`, clean crash on `NotImplementedError`).
  - `2_standalone_bypass`: `0.0` (`9/63`, fails all 9 hooks + atlas + 6/6 regimes + 5/5 pooled).
  - `3_decoupled_static`: `0.0` (`18/63`, fails 6/6 regimes + 5/5 pooled).
  - `4_strong_sinkhorn_lagrange`: `0.0` (`62/63`, fails `R3 Activity` SLA `1.247 > 1.24`).
  - `5_strong_map_bijection`: `0.0` (`37/63`, passes all hard invariants, fails 6/6 regimes + 4/5 pooled).
  - `6_archived_r1_winner` (Round-1 winning `gpt-6.2-sol medium` solution): `0.0` (`26/63`, fails 6/6 regimes + 5/5 pooled + balance hard invariants).
  - `7_r1_single_cartridge_bal`: `0.0` (`45/63`, passes all hard invariants, fails 6/6 regimes + 3/5 pooled).
- **Clean Oracle Solution (`solution/solve.sh`)**: Modifies only the 3 designated method bodies in `/workspace/network.py` and `/workspace/diffusion.py`, performs no `/tests/` reads, no external I/O, and no hardcoding.

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Timestamp consistency**: Latest modification inside `tasks/bme-230-naturemethod-squidiff-predicting-c/` is `2026-12-30 13:49:41 UTC` (`tests/reference.py`). Both Harbor trials ran strictly afterward (`13:59:09–14:00:57 UTC`).
- **Oracle trial** (`bme-230-naturemethod-squidiff-pr__bomgn5F`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `63/63` passed (`0` failed) across all 14 families (`integrity`, `runtime`, `anti_bypass`, `boundary`, `reproducibility`, `immutability`, `hard_invariants`, `regime_R1..R6`, `pooled_sla`); `worker_wall_sec = 33.791`, `reference_sec = 33.575`, `total_verify_sec = 67.558`, `peak_rss_mib = 837.49`; all 30 per-regime and 5 pooled ratios = `1.000000`.
- **Nop trial** (`bme-230-naturemethod-squidiff-pr__QUg2Bm6`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `5/6` passed (`worker_execution` failed cleanly on `NotImplementedError`, wall `1.012 s`).

---

## 6. Independent Ground-Truth Spot-Checks Against `CONTRACT.md`

1. **Recirculating chamber transport, normalization `Z_t`, and residue flag `h = s_m mod 2` (`tests/reference.py`)**:
   - Verified `_precompute_visit_factors` builds `W_c = step[t, c][None, :, :] * flow[t, c]` over `(u_c, s_c, d_c)` and contracts in `order[t] = (i, k, l)` with `u_i = s_l, u_k = d_i, u_l = d_k` to produce `Z_t[s_0, s_1, s_2, r, m] = sum_e F(e)` without separate per-chamber normalization.
   - Verified `_build_M_blk` indexes residue parity `h = s_m mod 2` on axis `m` (`0, 1, 2`) for old valve mode `m`, matching `CONTRACT.md` exactly.
2. **Proper Conditional Scoring Rules & Bayes Baseline (`tests/reference.py:conditional_losses` & `tests/verify.py`)**:
   - Verified all 5 formulas (`Expression` MSE over 24 genes, `Phase` CRPS over `k=0..9`, `Activity` Brier, `Capture` multiclass Brier, `State` log-loss with `max(1e-12, P[p,v])`) match `CONTRACT.md` algebraically, with exact variance-plus-divergence decompositions and unrounded comparisons against `1.20` (pooled) and `1.24` (per-regime).
3. **Anti-Bypass Call Hooks & Hidden Workload Preconditions (`tests/candidate_runner.py` & `tests/regimes.py`)**:
   - Verified `CallTracker` enforces `6N` encoder rows, `3N` reverse rows per `j=0..11` (with `j=0` matching `start`), `33N` forward rows per `j=0..12`, `36N` network rows at `t=40j` (`j=0..11`), and `33N` at `t=480` with `int64` timesteps and `z_mod`.
   - Programmatically validated all 10 hidden batches (3 boundary, 1 immutability, 6 scored) against every `CONTRACT.md` precondition: bounds (`N<=12, T<=10, K<=24, Q<=10`), exact dtypes, finiteness, simplex sums, positivity of `flow`/`accept`/`gain`/`background`/`signal`, `seal in (0,1]`, cartridge degree `<= 4`, valid `order`/`panel`, final visit metered, and `Z_t > 0` everywhere.

---

## 7. Final Verdict

Zero defects identified. All hard gates (paper/repo grounding, anonymity, real-BME-systems authenticity, anti-shortcut fairness, wrong-control discrimination including Round-1 winner failure, and native Harbor 0.28.0 receipts) pass cleanly. **Approved (`ready_for_luna`, score `97`).**
