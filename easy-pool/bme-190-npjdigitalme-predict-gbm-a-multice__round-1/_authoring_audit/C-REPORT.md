# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-190-npjdigitalme-predict-gbm-a-multice` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Real Defects**: `0`

---

## 1. Iron Law — 2025–2026 Full-Text Paper & Official Upstream Repo Verification

| Check | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026` (*npj Digital Medicine*, DOI `10.1038/s41746-026-03194-0`, arXiv `2509.13360v2`, 15 Mar 2026). |
| `paper.pdf` valid PDF on disk | PASS | `pdfinfo` confirms valid PDF 1.7, 17 pages, `4,936,078` bytes, matching title & authors (*PREDICT-GBM: A multi-center platform to advance personalized glioblastoma radiotherapy planning*, L. Zimmer et al.). |
| `paper.txt >= 14,000` chars | PASS | `80,647` bytes on disk, full text matching `paper.pdf`. |
| `PROVENANCE.md` paper-to-code mapping | PASS | Maps §2, §3, §4, §9, Figs. 2/5/6/7–8, Tables 1–3 to concrete upstream files (`pipeline.py`, `preprocessing/norm_ss_coregistration.py`, `preprocessing/dirac.py`, `evaluation/evaluate.py`, `evaluation/metrics.py`, `utils/utils.py`), and explicitly documents the Round 1 synthetic acquisition/conservation boundary. All 12 cited files exist in `upstream-repo/`. |
| `upstream-repo/` exact `head_sha` | PASS | `git rev-parse HEAD` == `e845f0f70563339743600a264725391673761d39` (`https://github.com/brainlesion/predictgbm`), matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive upstream integration on critical path | PASS | Task executes directly through the upstream module hierarchy (`pipeline.py`, `preprocessing/norm_ss_coregistration.py`, `evaluation/evaluate.py`, `evaluation/metrics.py`). Immutable SHA-256 checks + module-global call observation enforce integration on every case; `ctrl2_standalone_bypass` scored `0.0` (`10/198`). |

---

## 2. Day-1 Anonymity, Hygiene & Zero Provenance Leak Audit

- **Agent-visible scan (`instruction.md`, `task.toml`, `environment/**`)**: Case-insensitive regex scan for paper title (`predict-gbm`, `predict_gbm`, `predictgbm`, `multicenter`/`multi-center`), repo/org (`brainlesion`), all author surnames (`zimmer`, `weidner`, `balcerak`, `kofler`, `krupa`, `ezhov`, `cepeda`, `lowengrub`, `menze`, `wiestler`), venue/IDs (`npj`, `10.1038`, `2509.13360`, `arxiv`, `biorxiv`, `github`, `gitlab`) returned **0 matches**. No task-root `README.md` exists.
- **Full task tree scan (`tasks/bme-190-npjdigitalme-predict-gbm-a-multice/**`)**: Scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), internal paths (`/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **License hygiene**: `environment/LICENCE` is byte-for-byte identical to upstream `LICENCE` (Apache 2.0, containing only generic boilerplate copyright, zero paper/author/repo attribution), and modified source files carry changed-file notices.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic Biomedical Engineering Computation**: Genuine 3D multi-modal (T1c/T2) diffeomorphic longitudinal glioblastoma MRI registration coupled with orthogonal 4-packet interleaved slice motion (`i[2] % 4` axial T1c, `i[1] % 4` coronal T2) and zero-sum packet gains, opposite-polarity phase-encoding susceptibility distortion (`±B(y)e`), surgical resection cavity missing-tissue deformation recovery (~18 mm reverse expansion), anisotropic physical-margin radiotherapy target construction (`create_standard_plan`, `topk_plan` with `float32(1-d/D)` fallback), and dual recurrence coverage auditing (trilinear baseline occupancy `R` vs mass-conserving follow-up volume deposition `M`). Not a JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Dockerfile & Runtime Hygiene**: `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, preserves default `root` user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically with peak verifier RSS `138.92 MiB` (`<= 3072 MiB` limit).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit

- **Non-triviality & Anti-Leak**: The inverse problem is genuinely non-convex and ill-posed (not self-fuzzable and not a self-certifiable convex KKT system). `environment/CONTRACT.md` specifies the forward acquisition physics, coordinate conventions, exact mathematical definitions, safeguards, and all 20 ceilings without leaking closed-form solver recipes (e.g., DCT basis, L-BFGS-B, Charbonnier weights, or dropout recovery).
- **Solution Integrity (`solution/solve.sh`, `refine.py`, `interp.cpp`)**: Verified clean. Compiles a 39-line C++ cubic B-spline + spatial gradient evaluator (`interp.cpp`), adds physical `sampling=spacing` to `evaluation/evaluate.py`, and appends a principled two-stage coarse-to-fine DCT-basis joint variational optimizer (`refine.py`) with zero `/tests/` access, zero cheating, and deterministic CPU execution.
- **100% Fairness & Headroom**: Every tested invariant, unit convention, tie-breaker, safeguard, and ceiling is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`. Across all 20 continuous ceilings, oracle headroom ranges from **`+15.41%`** (Motion log volume change: `0.0118` vs `0.014`) to **`+37.13%`** (Motion recurrence transport: `0.0251` vs `0.040`), satisfying `>= 15%` headroom on every metric, with `6.08×` runtime headroom (`98.672 s` vs `600 s`). Zero host-load microbenchmarks.
- **Wrong-Control Discrimination (5/5 Failed `0.0`, Executed After Latest Verifier Edit `16:15:25`)**:
  - `ctrl1_nop`: `reward=0.0` (`10/198`, pooled disp `3.0872 mm` vs `0.171 mm`).
  - `ctrl2_standalone_bypass`: `reward=0.0` (`10/198`, proves critical-path integration).
  - `ctrl3_decoupled_static`: `reward=0.0` (`83/198`, pooled disp `3.0677 mm`).
  - `ctrl4_strong_competent` (exact `evaluate.py` + Huber 12-DOF affine + smooth receive bias + zero-sum 4-packet `t/a` + coarse-to-fine smooth nonrigid `g` + exact Newton inverse `f`, without joint `±B(y)e`/cavity model): `reward=0.0` (`82/198`, failed all 4 regimes and all 20 ceilings; pooled disp `0.9005 mm`).
  - `ctrl5_r0_winner` (archived Round 0 winning solver from `gpt-6.2-sol medium`): `reward=0.0` (`141/198`, failed all 4 regimes and all 20 ceilings; pooled disp `1.0648 mm`).

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-190-npjdigitalme-predict-gbm-a-multice-{oracle,nop}` (both executed at `16:15:33`–`16:18:11`, strictly after the last task/test file modification at `16:15:25`):

| Run | Trial Dir | `reward.txt` | `exception_info` | `n_errors` | Checks Passed | Elapsed (s) | Peak RSS (MiB) |
|---|---|---:|---|---:|---:|---:|---:|
| Harbor `oracle` | `bme-190-npjdigitalme-predict-gbm__RZtiZT9` | `1.0` | `null` | `0` | `198/198` (all 8 families, 160 pairs) | `98.672` | `138.92` |
| Harbor `nop` | `bme-190-npjdigitalme-predict-gbm__u2Re4uv` | `0.0` | `null` | `0` | `10/198` | `23.390` | `120.36` |

All immutable and starter SHA-256 hashes in `tests/b_grader.py` match `environment/` and `PUBLIC-HANDOFF.md` byte-for-byte. No redundant `harbor run` needed.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Kuhn 6-tetrahedra cell orientation (`tests/b_metrics.py:min_kuhn_tetrahedra_ratio`)**: Iterates over all 6 permutations of `(0, 1, 2)` from each elementary cell's low corner, maps vertices via `idx * sp + u`, computes `det([m1, m2, m3]) / (sgn(perm) * sp0 * sp1 * sp2)` across all cells including exterior, and enforces strict `> 0.0` for both `f` and `g`. Matches `CONTRACT.md` exactly.
2. **Jacobian `J(u) = det(I + Du)` (`tests/b_metrics.py:compute_jacobian_det`)**: Uses `np.gradient(u[..., a], sp[b], axis=b, edge_order=1)` (centred interior differences divided by `2 * sp[b]`, 1st-order one-sided differences on faces, no mask-boundary adjustment), enforces `0.45 <= J <= 2.25` at every grid point including exterior, and computes two-direction RMS of `ln J(u) - ln J(u*)` over `brain` (`f`) and `post[0] > 0` (`g`). Matches `CONTRACT.md` exactly.
3. **`topk_plan` physical fallback & C-order tie-breaking (`tests/b_metrics.py:reference_topk_plan`)**: Checks `int((brain & (scores > 0)).sum()) >= k`; when sparse, computes `d = distance_transform_edt(~pos_in_brain, sampling=sp)` in `float64`, `D = float(d.max())`, and `np.float32(1.0 - d / D)`, with no fallback on fully positive grids; selects `candidates[np.argsort(rank_vals, kind="stable")[-k:]]` so larger C-order flat index wins exact ties. Matches `CONTRACT.md` and `tests/b_phantom_gen.py` unit tests 1–6 exactly.
4. **Dual recurrence transport (`reference_occupancy` & `reference_deposit`)**: `R` uses float64 `map_coordinates(H, i + f/spacing, order=1, mode="nearest").clip(0, 1)`; `M` clamps `j + g/spacing` to `[0, S-1]` and distributes trilinear corner weights via `np.add.at` without clipping or renormalization, conserving exact total count even on upper grid faces. Matches `CONTRACT.md` and `environment/pipeline.py` identically.
5. **Follow-up acquisition physics (`tests/b_phantom_gen.py:generate_case`)**: Verifies `S in [28, 34]^3`, `spacing in [3, 6]^3`, orthogonal 4-packet indices (`i[2]%4` ch0, `i[1]%4` ch1) with exact zero-sum translations (RMS in `[1.42, 2.09]`) and gains (`|a| <= 0.139`), opposite-polarity smooth `B(y)` along `e=(1,0,0)` clipped within `[-3.98, 3.98]`, order-3 prefiltered spline sampling (`mode="nearest"`), independently perturbed follow-up skull support, receive bias/scale/offset, localized axial attenuation, zero-padded axis-1 ghosting, and Gaussian noise in `[0.009, 0.0138]`. Matches `CONTRACT.md` 100%.

---

## 7. Final Recommendation

Approve **`ready_for_luna`** immediately.
