# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-215-neurips-csbrain-a-cross-scale-spat`

## Verdict: **APPROVE (`ready_for_luna`)** — Score: **96 / 100**

Zero defects found across provenance grounding, anonymity hygiene, real-BME-systems authenticity, anti-shortcut fairness, Role B baseline discrimination, and native Harbor 0.28.0 receipts.

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| Publication year in `{2025, 2026}` | **PASS** | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025, *CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding*). |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | **PASS** | `paper.txt` = `155,994` bytes; `paper.pdf` resolves to a valid PDF v1.5 document (46 pages). |
| `PROVENANCE.md` section/equation → repo mapping | **PASS** | Maps §2.1, §2.2 Eqs (1)–(2), §2.3 Eqs (3)–(6), §2.4 Eq (7), §§3.1–3.3, and Apps B/E/F to `models/CSBrain.py`, `models/CSBrain_transformer.py`, `models/CSBrain_transformerlayer.py`, `pretrain_main.py`, and `utils/util.py`. |
| Official `upstream-repo/` + exact `head_sha` | **PASS** | `git rev-parse HEAD` = `185aee55b24d0410a830df8dd08d03f675616998`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive source integration on critical path | **PASS** | `environment/recorder.py` directly embeds the upstream `PatchEmbedding`, `TemEmbedEEGLayer`, `BrainEmbedEEGLayer`, `EncoderLayer`, `RegionAttentionMaskBuilder`, `Encoder`, `Recorder`, `_weights_init`, `generate_area_config`, and 19-channel topology (`LABELS`, `REGIONS`, `ORDER`). Identity-checked forward hooks enforce real execution of all 6 submodules; `standalone_bypass` (`copy.deepcopy(self)`) scores `0.0` (`15/44`, `0/12` on `anti_bypass_and_hard_invariants`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/recorder.py`, `environment/smoke.py`): Case-insensitive grep for paper title, author names, venue (`NeurIPS`), dataset names (`TUEG`, `Siena`, `HMC`), `CSBrain`, arXiv/bioRxiv/DOI, GitHub/GitLab URLs returned **0 matches**.
- **Entire task directory** (`tasks/bme-215-neurips-csbrain-a-cross-scale-spat/**`): Grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T07_NRE"`, `difficulty = "hard"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Resource Hygiene

- **Authentic BME Computation**: Combines (a) repairing three real architectural/indexing defects in the upstream multi-scale spatiotemporal EEG encoder (channel ordering on mask and output inversion, `TemEmbedEEGLayer` feature/time axis transpose vs raw `view`, and `EncoderLayer._inter_window_attention` unmasked short-tail padding) with (b) solving a coupled spatio-temporal-spectral Gaussian-process + robust nonlinear neural-telemetry inverse problem across a 19-channel 10–20 EEG cap (200 Hz, CAR referencing, longitudinal bipolar chains, 8–30 Hz spectral band recovery, heavy-tailed impulsive telemetry corruption). Not a toy JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, preserves root user, pins CPU BLAS/PyTorch threads to 2, and bakes an immutable `/opt/factory.py`.
  - Runs 100% offline and deterministically on CPU.
  - Peak RSS = `665.23 MiB` (`21.7%` of `3072 MiB` budget); oracle verifier time = `52.38 s` (`11.5×` margin under `600.0 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Role B Discrimination Verification

- **No Recipe Leak / No Self-Fuzzable Shortcut**: `CONTRACT.md` defines coordinates, generative prior equations, firmware semantics, hard invariants, and metric formulas without leaking the primal-dual preconditioned L-BFGS + Cauchy/log-loss solver strategy.
- **Solution Cleanliness**: `solution/solve.sh`, `solution/repair.py`, and `solution/inverse.py` operate strictly inside `/workspace` and never inspect `/tests/` or hardcode answers.
- **Fairness & Headroom**:
  - Every aggregate continuous SLA has `>= 18.5%` oracle headroom: `W: 0.0929 <= 0.130 (+28.55%)`, `D: 0.5423 <= 0.666 (+18.58%)`, `S: 0.0265 <= 0.0845 (+68.65%)`, `B: 0.1173 <= 0.144 (+18.51%)`, `Z: 0.0290 <= 0.0500 (+41.96%)`.
  - Note: Two individual stress regimes have tighter single-axis margins (R5 `Z = 0.0594 <= 0.063`, +5.75%; R7 `B = 0.1932 <= 0.209`, +7.57%), which is acceptable given deterministic CPU execution, `>= 18.5%` headroom across all aggregate SLAs, and zero flaky timing checks.
- **Competent Baseline Discrimination** (independently verified in `authoring/.../b-controls/`):
  - `nop`: `0.0` (`6/44`, fails 5 families)
  - `standalone_bypass` (`copy.deepcopy(self)`): `0.0` (`15/44`, fails 5 families, `0/12` on `anti_bypass_and_hard_invariants`)
  - `decoupled_mmse` (exact float64 CG linear GP MMSE, ignores backup): `0.0` (`30/44`, fails 3 families)
  - `strong_l2_map` (genuinely strong: fixed firmware + exact GP prior + L-BFGS L2 MAP through encoder): `0.0` (`27/44`, fails 5 families)
  - `strong_huber_adam` (genuinely strong: fixed firmware + exact GP MMSE warm start + robust Huber Adam polish): `0.0` (`32/44`, fails 3 families)
  - `strong_spatial_huber` (genuinely strong: fixed firmware + spatial Wiener + L-BFGS Huber MAP): `0.0` (`28/44`, fails 4 families)

---

## 5. Native Harbor 0.28.0 Receipt Verification & Ground-Truth Spot-Checks

### Harbor Receipts Checked (No Redundant Re-Run Required)
- **Oracle** (`bme-215-neurips-csbrain-a-cross-scale-spat-oracle/bme-215-neurips-csbrain-a-cross__ThcP5nr`):
  - `verifier/reward.txt` = `1.0`, `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 58fdf87c4eb43415c12fa3207d36a542d8594b2bc74ecd1caa88237df52f1fd1`.
  - `verifier/results.json`: `44/44` passed across all 7 families (`calibration_integrity` 3/3, `firmware_conformance` 10/10, `anti_bypass_and_hard_invariants` 12/12, `regimes_moderate` 5/5, `regimes_stress` 5/5, `aggregate_sla` 5/5, `boundary_and_resource_budget` 4/4).
  - Verified zero task files were modified after the Harbor oracle run timestamp (`2026-12-30T10:08:32Z`).
- **Nop** (`bme-215-neurips-csbrain-a-cross-scale-spat-nop/bme-215-neurips-csbrain-a-cross__8RvrZ8C`):
  - `verifier/reward.txt` = `0.0`, `result.json`: `exception_info: null`, `reward_valid: true`, identical `task_checksum`.
  - `verifier/results.json`: `6/44` passed across 7 families.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Short-tail inter-window attention (`ref_firmware.py` vs `CONTRACT.md` & `repair.py`)**: `CONTRACT.md` mandates patches attend strictly to real patches with the same index mod 5 and a short last group contributes no artificial keys/values. `ref_firmware.py` slices real `range(rem, patches, 5)` sequences; `solution/repair.py` applies `key_padding_mask` to padded slots. Oracle conformance errors on `N=6, 7, 12` are `0.0` (output) and `<= 6.1e-7` (grad), well inside `3e-5`.
2. **Spectral (`S`) and Bipolar (`B`) metrics (`ref_firmware.py` vs `CONTRACT.md`)**: `S` computes squared rel-L2 on unnormalized 200-pt `rfft` magnitudes at bins `8:31` (8..30 inclusive, rectangular window, no mean removal, float64); `B` computes squared rel-L2 across the exact 18 consecutive edges of the 5 specified longitudinal chains for patches where either endpoint is lost. Exact 1:1 match with `CONTRACT.md`.
3. **Zero-patch gradient (`n12_short_tail_zero`) & CAR/Amplitude invariants (`run_verifier.py` vs `CONTRACT.md`)**: `workloads.py` explicitly tests an unmasked all-zero patch (`abs(rfft(0))` zero derivative) and an all-channel masked patch; `run_verifier.py` enforces `|x| <= 1.0`, `car_max <= 1e-6`, exact visible equality, telemetry rel-L2 `<= 3e-5`, and stateless determinism replay (`<= 1e-5`), all directly matching `CONTRACT.md`.
