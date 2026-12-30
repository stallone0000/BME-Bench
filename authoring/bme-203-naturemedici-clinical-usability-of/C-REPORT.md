# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-203-naturemedici-clinical-usability-of` (Round 1)

- **Verdict**: **`ready_for_luna`** (Score: **96 / 100**, **0 defects**)
- **Task ID**: `bme-203-naturemedici-clinical-usability-of` (`T11_BHI`, stack `neuro-signal`, CPU-only, Round 1)
- **Harbor 0.28.0 Receipts**: `oracle = 1.0` (`46/46` passed, `54.393s`, `0.967 GiB` RSS, `exception_info = null`), `nop = 0.0` (`6/46` passed, `40/46` failed, `exception_info = null`)

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)

| Check | Evidence | Status |
| --- | --- | --- |
| Publication year in `{2025, 2026}` | `seed_spec.json` & `paper.txt`: Nature Medicine (2026), DOI `10.1038/s41591-026-04488-2`, `pub_year = 2026` | PASS |
| Full-text `paper.pdf` & `paper.txt` (`>= 14,000` chars) | `paper.pdf` is a valid PDF 1.5 document (31 pages); `paper.txt` exists on disk with **139,318 bytes** (full text verified) | PASS |
| `PROVENANCE.md` mapping | Maps concrete paper sections/line ranges (`135–186`, `1317–1373`, `6524–7095`, Figs. 3–5) to upstream files (`dlif_pipeline/MIL/mil/models/att_mil.py`, `dlif_pipeline/MIL/model/torch_utils.py`, `dlif_pipeline/MIL/mil/_params.py`, `mask_modalities.py`, `fairness_analysis.ipynb`) | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD` = `4913bed369b37346b03b4cd030f2450b694fe5b9`, matching `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive upstream code on critical execution path | `environment/att_mil.py` is directly derived from `upstream-repo/dlif_pipeline/MIL/mil/models/att_mil.py` (Apache 2.0 header + trailing-whitespace cleanup + `# PANEL EXTENSION` stubs); `environment/MIL/model/torch_utils.py` is byte-for-byte identical to `upstream-repo/dlif_pipeline/MIL/model/torch_utils.py`. Verifier enforces exact SHA-256 of both frozen files and 14 forward hooks on `encoders[0..3]`, `fc_mus[0..3]`, `decoders[0..3]`, `attention`, and `head` (`ctrl2_standalone_bypass` scored `0.0`, `6/46`). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Expanded case-insensitive grep across `tasks/bme-203-naturemedici-clinical-usability-of/`**: **0 matches** for paper title, authors (`Prelaj`, `Miskovic`, `Sacco`), venue (`Nature Medicine`), DOI (`10.1038`, `doi.org`), arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo/consortium names (`i3lung`, `ai-on-laboratory`, `pdss`, `nsclc`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`environment/LICENSE`**: Standard generic Apache 2.0 boilerplate with zero copyright-holder/author leaks.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource limits (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME Computation**: Executes the real upstream PyTorch multimodal mixed-attention MIL + cross-modal VAE architecture (`MultiModal_Mixed_Attention_MIL`) across 4 oncology modalities (clinical/baseline `[11]`, CT descriptors `[128]`, digital pathology `[768]`, genomic alterations `[4]`) to audit endpoint calibration (DCR, OS6, OS24), tied Cox partial-likelihood survival scores across 4 time bands, 12 directed cross-modal reconstruction MSEs, and exact 6-permutation Shapley dependence on optional modalities across preview and final historical cuts, followed by irrevocable 4-release sequential matched-pair arm allocation conserving all 27 two-cut joint test-availability histories under dual-channel cumulative carry and minimax regime tail safety limits.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, retains default root user, sets 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically, and stays well within RAM (`0.967 GiB < 3.0 GiB`) and runtime (`54.393s <= 560s`, 10.3× Python margin / 11.0× Harbor margin).
- **Solution Integrity**: `solution/solve.sh` only appends `solution/extension` below `# PANEL EXTENSION` and compiles `solution/panel.cpp` (`-O3`, deterministic fixed-seed PRNG, single-threaded) into `/workspace/panel.so`; zero access to `/tests/` or shortcuts.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit (PASS)

- **Non-triviality & Anti-Leakage**: `CONTRACT.md` specifies exact interface, audit formulas, conservation laws, and ceilings without leaking any optimization algorithm (no mention of simulated annealing, Eulerian repair, or 4-edge hash-exchange). The coupled 27-history Eulerian conservation + 96-dimensional dual-channel cumulative carry minimax problem is genuinely hard and non-self-certifiable.
- **Round 1 Upgrade vs Round 0 Winner (`HARBOR-SOL62M-R0.json`)**: Round 0's winning solver used a single-cut 8-pattern allocator (`constexpr int patterns = 8`). Round 1 upgrades the problem to two historical cuts, 27 joint test-availability histories, 4 irrevocable sequential releases with dual-channel cumulative carry, and 6 hidden regimes with tail safety ceilings. Role B's `ctrl4_round0_8pattern` proves the Round 0 winning strategy fails immediately with `0.0` (`9/46`) across 3/6 probes and all 72 studies.
- **Role B Control Discrimination (verified directly in `b-controls/r1/results/`)**:
  - `ctrl1_nop` (Harbor `nop`): `0.0` (`6/46`)
  - `ctrl2_standalone_bypass`: `0.0` (`6/46`) — caught by all 14 module execution hooks
  - `ctrl3_decoupled_myopic`: `0.0` (`18/46`, pooled `2.02–2.69`) — fails all 6 regimes and pooled SLAs
  - `ctrl4_round0_8pattern` (Round 0 winning strategy): `0.0` (`9/46`) — fails 27-history conservation on 3/6 probes & all 72 studies
  - `ctrl5_strong_competent` (compiled C++ `-O3` cycle search): `0.0` (`18/46`, pooled `0.102–0.112`) — fails all 6 regimes & pooled SLAs
  - `ctrl6_audit_boundary_bug`: `0.0` (`8/46`) — caught by `probe_landmark_survival_boundaries` & all 6 regimes
  - `ctrl7_strong_2opt` (compiled C++ `-O3` 16-restart 2-opt + 2..5-cycle search + minimax reweighting): `0.0` (`18/46`, pooled `0.0940–0.1030`) — fails all 6 regimes (`0.0963–0.1283` vs `0.075–0.083`) & all 4 pooled SLAs
- **Fair Oracle Headroom**: Minimum oracle headroom across all 28 continuous metric axes (4 pooled + 24 regime safety ceilings) is **23.5%** (`R5_safety_endpoint_calibration`: `0.061225 / 0.080`), comfortably exceeding the `>= 15%` fairness requirement.

---

## 5. Harbor 0.28.0 Receipts Verification & Ground-Truth Spot-Checks (PASS)

- **Receipt Integrity**: Both Harbor jobs in `synth/b-verify-jobs/bme-203-naturemedici-clinical-usability-of-{oracle,nop}` ran after the final mtime of all files in `tasks/bme-203-naturemedici-clinical-usability-of/` (`17:30:17+08` vs oracle `17:30:27+08` and nop `17:31:47+08`) with matching `task_checksum = 3be38cf63717d32fc8d0bd91b738d3f4cbc751079c6ce2cd4ca048f7d1d77e81`, `exception_info = null`, and `reward_valid = true`.
- **Ground-Truth Spot-Checks (`tests/verify.py` vs `environment/CONTRACT.md`)**:
  1. **Endpoint Calibration & Tied Survival Score (`ref_audit`, lines 370–411)**: Verified `T >= L` landmark survival even on death at `L` (`6.0`, `24.0`), zeroed residuals for live censoring `< L`, exact band boundaries `(0,6], (6,12], (12,24], (24,∞)`, shared risk sets `T_i >= t` for tied deaths and censoring at `t`, and overflow-safe `exp(h - max(h))`. Exact match with `CONTRACT.md`.
  2. **Cross-Modal Error & Shapley Optional-Test Dependence (`ref_audit`, lines 413–448)**: Verified ascending lexicographic ordered pairs `(s, t)` (`s != t`), `recons[t][:, s, :]` MSE divided by target width with absent-modality zeroing, and exact 6-permutation Shapley average intersecting before/after sets with `mask` (valid because `BatchNorm1d` is in `eval()` mode and strictly row-independent). Exact match with `CONTRACT.md`.
  3. **27-History Projection, Survival Flooring & Regime Tail Safety (`score_release_reference` & `compute_safety_scores`, lines 595–627, 971–980)**: Verified base-3 history encoding `sum((prev + fin) * 3^(j-1))`, SVD residual projection `D_perp` orthogonal to incidence matrix `B` (`s > 1e-10`, safe for 27-vertex graph incidence matrices), `0.4 × mean` survival band flooring per `z` coordinate before global `1e-16` floor, sign convention `s_vec = 1 - 2*assign`, `0.85 C'^2 + 0.15 L^2` channel max `Q_j`, and top-24 mean of `(2 Q_j + sum_{k!=j} Q_k)/5` against exact contract ceilings. Exact match with `CONTRACT.md`.
  4. **Generator Contract Compliance (`generate_release` & Probe 6)**: Verified even parity of all 27 joint histories (implying even parity of all 4-bit masks at both cuts), exact pair matching on center/sex/dcr, positive times, and valid administrative cutoffs.

---

## Final Score Breakdown (96 / 100)

- Paper & Official Repo Grounding + Critical-Path Code Integration: **25 / 25**
- Anonymity, Licensing & Task Hygiene: **20 / 20**
- Real-BME-Systems Authenticity & Engineering Depth: **20 / 20**
- Verifier Mathematical Soundness, Fairness & Headroom: **18 / 20** *(minor note: Probe 2 contains a harmless unused `p0, p1` local pair before `m_solo`)*
- Wrong-Control Discrimination & Harbor 0.28.0 Receipts: **13 / 15** *(all 7 controls fail cleanly with `0.0` and valid Harbor receipts exist; small deduction solely for leaving compiled `.so` artifacts inside private `b-controls/r1/`)*
- **Total**: **96 / 100** -> Approved as **`ready_for_luna`**.
