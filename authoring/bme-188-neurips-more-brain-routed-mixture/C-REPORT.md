# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-188-neurips-more-brain-routed-mixture` (Round 2)

**Verdict**: `ready_for_luna`  
**Score**: **96 / 100**  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)
- **Paper metadata (`seed_spec.json`)**: `pub_year = 2025`, *MoRE-Brain: Routed Mixture of Experts for Interpretable and Generalizable Cross-Subject fMRI Visual Decoding* (NeurIPS 2025, `arXiv:2505.15946v3`, 7 Oct 2025).
- **Local paper artifacts**:
  - `paper.txt`: exists on disk (**89,918 bytes** `>= 14,000` chars); header verified to match title, arXiv ID, and author list.
  - `paper.pdf`: exists on disk; `file -L` confirms valid `PDF document, version 1.7, 15 page(s)`.
- **Upstream repository (`upstream-repo/`)**:
  - Exists locally with exact `HEAD == 53bc5dbad9313717320452b6b6d0e43656e4f903` matching `seed_spec.json`.
  - Verified all upstream files and symbols cited in `PROVENANCE.md` at exact line numbers:
    - `routers.py`: `ExpertRouter` (L8), `DiffuseSpaceRouterCrossAttn` (L138), `DiffuseTimeRouterAttn` (L264), `DiffuseRouter` (L395)
    - `brain_moe_encoder.py`: `BrainMoEMulti` (L132), `forward` (L207)
    - `base_encoders.py`: `RidgeRegression` (L17), `BrainNetwork` (L32)
    - `nbs/viz_prf.py`: `create_prf_matrix` (L11)
- **PROVENANCE.md & Critical Execution Path Integration**:
  - `PROVENANCE.md` maps concrete paper sections/figures/equations (§§2.1–2.4, §3.1–3.5, Figs. 2a–2b, Eqs. 1–11, Appendices A–K) to the upstream files and documents Round 1 and Round 2 engineering extensions honestly.
  - Substantive upstream source code (`BrainMoEMulti`, `ExpertRouter`, `DiffuseRouter`, `DiffuseTimeRouterAttn`, `DiffuseSpaceRouterCrossAttn`, `RidgeRegression`, `BrainNetwork`, `prf.create_prf_matrix`) runs directly on the critical execution path in `environment/`. AST integrity against `/opt/frozen/*.py` is enforced, and Role B proved `2_standalone_bypass == 0.0` (8/46 passed, failing `ast_preserved`, `component_call`, and all 6 regimes).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Automated leak scan across `tasks/bme-188-neurips-more-brain-routed-mixture/`**:
  - Case-insensitive regex scan for paper title (`MoRE-Brain`, `more-brain`), all 6 author names, venue (`NeurIPS`), DOI, arXiv/bioRxiv IDs (`2505.15946`), GitHub/GitLab URLs, upstream dataset/auxiliary names (`MindEye`, `NSD`, `Natural Scenes`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
  - `environment/base_encoders.py` preserves only the standard third-party MIT license comment (`Copyright (c) 2023 MedARC`) for the residual mixer utility, which does not identify the seed paper or repo.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.
  - Confirmed no `[verifier.environment]` block exists.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic biomedical engineering & MRI inverse problem**:
  - Grounded in cross-subject fMRI visual decoding with population receptive-field (pRF) mapping (`prf.create_prf_matrix`), dual-timescale neurovascular adaptation (run-resetting fast `Q` + cross-run slow carryover `S` with terminal wash and rest attenuation), dual-path venous drainage (`h` prompt + `delayed` within-slab derangement `drain` preserving source vascular class), paired-plane SMS readout with latent segment-wise navigator states `(u[s], a[s])` and phase-encoding involutions, AR(1) + low-rank physiological noise, nuisance projection, motion censoring, unmarked intermittent slab faults, discrete eye-tracker origin registration `O[r,b]`, and the frozen 4-level hierarchical MoE conditioning probe (`BrainMoEMulti.condition`).
  - Not a JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2 BLAS/OMP/Torch threads, snapshots frozen starter files to `/opt/frozen/`, and runs 100% offline deterministically.
  - Combined verifier + worker peak RSS is **`1302.55 MiB`** (`661.84 + 640.71 MiB`), well under the `3072 MiB` (`3 GiB`) RAM+VRAM ceiling.
  - `solution/solve.sh` and `solution/adapter.py` only populate the three permitted method bodies and never access `/tests/`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Controls (PASS)
- **Non-shortcuttable coupled inverse problem**:
  - Requires coupled discrete-continuous inference across eye-tracker origin states, latent SMS navigator phase/leakage states, sparse slab-fault outlier detection, and nonlinear Gauss-Newton/CG reconstruction with cross-run slow-state adjoints. Neither self-fuzzable nor convex KKT self-certifiable.
  - `CONTRACT.md` specifies exact forward equations, coordinate conventions, and SLA limits without leaking solver recipes.
- **Oracle headroom (`>= 15%` required)**:
  - All 12 SLA metrics (6 pooled + 6 worst-regime) achieve **+22.34% to +31.67%** fair oracle headroom:
    - `W`: pooled `0.03096` vs `0.0433` (**+28.5%**), max-regime `0.03476` vs `0.0468` (**+25.7%**)
    - `X`: pooled `0.15183` vs `0.1955` (**+22.3%**), max-regime `0.15429` vs `0.2050` (**+24.7%**)
    - `dX`: pooled `0.27888` vs `0.3710` (**+24.8%**), max-regime `0.28378` vs `0.3820` (**+25.7%**)
    - `S`: pooled `0.03141` vs `0.0438` (**+28.3%**), max-regime `0.03433` vs `0.0473` (**+27.4%**)
    - `D`: pooled `0.04403` vs `0.0625` (**+29.6%**), max-regime `0.04612` vs `0.0675` (**+31.7%**)
    - `C`: pooled `0.10609` vs `0.1390` (**+23.7%**), max-regime `0.10865` vs `0.1475` (**+26.3%**)
- **Verified wrong-control discrimination (`b-controls/results/*/results.json`)**:
  - `1_nop`: `reward = 0.0` (7/46 passed)
  - `2_standalone_bypass`: `reward = 0.0` (8/46 passed; fails AST, component, all 6 regimes)
  - `3_decoupled_static`: `reward = 0.0` (17/46 passed; fails all 6 regimes and all 6 SLA axes)
  - `4_strong_competent_baseline` (full GLS, slab-fault EM, SMS unmixing, delayed drainage, fast adaptation `Q`, exact `O`, omitting only cross-run slow carryover `S`): `reward = 0.0` (36/46 passed; fails all 6 regimes and 4/6 SLA axes)
  - `5_r1_winner` (Round 1 winning solver from `HARBOR-SOL62M-R1.json`): `reward = 0.0` (30/46 passed; fails all 6 regimes and all 6 SLA axes)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)
Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Task integrity**: Latest task file mtime (`2026-12-30 17:07:30`) strictly precedes Harbor job start (`2026-12-30T09:20:32Z` / `17:20:32+08:00`); both runs share identical `task_checksum = 5906b65a7476ceb2d93d08f18ae0b9232c24b19a57e4f8eb36cb63bf34c4f271`.
- **Oracle (`bme-188-neurips-more-brain-route__WrTC29c`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null` and `reward_valid: true`.
  - `verifier/results.json`: `46/46` passed across all 12 families, `elapsed_sec = 46.39s` (limit `600s`; per-subject `1.32s–1.94s` vs `45s`), `peak_rss_mib.total = 1302.55 MiB`, exact replay diff `0.0`, `O` exact on `24/24` subjects.
- **Nop (`bme-188-neurips-more-brain-route__4TsVAkQ`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null` and `reward_valid: true`.
  - `verifier/results.json`: `7/46` passed (`39` failed with `NotImplementedError: calibrate`), `elapsed_sec = 2.87s`, `peak_rss_mib.total = 1125.75 MiB`.

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **pRF Coordinate Convention & Normalization (`phantoms.py:build_maps` vs `CONTRACT.md`)**:
   - `g_pts = np.linspace(-3.5, 3.5, 8)` with `meshgrid(g_pts, g_pts)` places row 0 at `y = -3.5` (smallest `y`) and column index increasing rightward; center is `gaze + xy`; isotropic Gaussian normalized over 64 points to unit sum and scaled by `W[v, c]` into `64*c + 8*row + col`. Exact match (oracle max error `<= 1.78e-15` vs `1e-9` tolerance).
2. **Dual-Timescale Neurovascular History & Dual-Path Drainage (`phantoms.py:forward_runs` vs `CONTRACT.md`)**:
   - Verified `H[e] = d^2 / (0.64 + d^2)`, `b[e] = d[e] / (1 + strength*Q[e] + tonic*S[e])`, `B_del[e] = b[e] * (base + divert * (0.6*H[e] + 0.4*S[e]))`, `Q` resets to 0 per run while `S[0]` carries over `rest * S[E]` across test runs, `S_pre[e]` records pre-event `S[0..E-1]` before wash update, and delayed path convolves with `delayed[group[v]]` of the **source** voxel `v` into unique permutation destination `drain[v]`. Exact match.
3. **Spatial Differences, Paired-Plane SMS Involution & Component Sign-Antisymmetry (`phantoms.py` & `verify.py` vs `CONTRACT.md`)**:
   - `spatial_diffs` computes right-minus-left (`[:, :, :, 1:] - [:, :, :, :-1]`) and upper-minus-lower (`[:, :, 1:, :] - [:, :, :-1, :]`) with no boundary extension, matching `y` upward and row 0 at smallest `y`.
   - `_assert_contract_invariants` enforces `alias` involutions (`p[p] == arange(V)`) swapping paired slabs `(p // 24) ^ 8 == arange(V) // 24`.
   - `call_component` verifies `M_arb` accuracy (`<= 1e-9`), `O_pos == O_neg`, `||X+|| > 1e-3`, `||X- + X+|| / ||X+|| <= 0.05`, and `||X- - X+|| / ||X+|| >= 1.5`, mathematically exact because `H(d)` is even in `d`, making `D` odd in `M * X` under symmetric zero-mean prior `N(0, cov)`.

---

## Summary
All hard gates (2025 paper + official repo grounding, critical-path integration, Day-1 anonymity, real-BME-systems authenticity, fairness, oracle headroom `22.3%–31.7%`, strong baseline + R1-winner discrimination, and native Harbor 0.28.0 receipts) pass with zero defects. Approved for `ready_for_luna`.
