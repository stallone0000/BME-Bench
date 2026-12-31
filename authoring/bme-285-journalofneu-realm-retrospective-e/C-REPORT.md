# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-285-journalofneu-realm-retrospective-e`

**Verdict**: `ready_for_luna` | **Score**: `96 / 100` | **Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026`, Journal of Neural Engineering, DOI `10.1088/1741-2552/aec6de`, title *"REALM: retrospective encoder alignment for LFP modeling"*, official repo `https://github.com/percyance/realm`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-285-journalofneu-realm-retrospective-e/paper.txt` exists on disk: **165,599 chars** (167,333 bytes, well above the 14,000-char minimum).
  - `authoring/bme-285-journalofneu-realm-retrospective-e/paper.pdf` exists on disk: **3.8 MB**, valid **PDF 1.7, 46 pages** (`pdfinfo` verified).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section- and equation-level mapping from manuscript (§2.1, §2.2 (1)–(5), §2.3.1 (6)–(14), §§2.3–2.3.2 (15)–(16), §2.4 Fig 4 (17) / §4.2 / S4.2, §§3.1–3.3 (18) / §4.6 / S4.4–5, §5 limitations) to upstream repo files (`models/layers.py`, `models/encoder.py`, `scripts/eval_labelfree.py`, `checkpoints/realm_makin.pt`), backed by `parity.log` verifying exact export of all `4,857,365` float32 scalars and bit-identical 500-frame causal output.
- **Upstream Repo & Critical-Path Integration**:
  - `authoring/bme-285-journalofneu-realm-retrospective-e/upstream-repo/` exists on disk with exact verified `HEAD = 878173639e67f17b57d4dc0ab059297160b9796a`.
  - Direct substantive source integration on the execution and scoring critical path:
    - `environment/core/layers.py` matches `upstream-repo/models/layers.py` verbatim except anonymized comment lines (full `DropPath`, `RotaryEmbedding`, `SSD`, `Mamba2Block`, `BiMamba2Block`).
    - `environment/core/encoder.py` immutable prefix preserves `upstream-repo/models/encoder.py`'s neural tokenizer + 10-layer causal Mamba-2 `Encoder` (renamed from `REALMEncoder`, unused `session_embed` removed) and loads `environment/student.f32` (19,429,460 bytes exported from `checkpoints/realm_makin.pt`).
    - `environment/core/probe.py` immutable prefix directly integrates upstream `past_context` and `r2_axes` from `upstream-repo/scripts/eval_labelfree.py`.
    - `tests/grader.py` verifies exact SHA-256 digests of immutable files and prefixes, compiles pristine `Encoder` and `r2_axes` from those verified prefixes, evaluates `feature_loss` via `Encoder.load().embed` and `motor_error` via `r2_axes`, and requires both `Recovery` and `Readout` suffixes to be modified and executed in isolated workers (`standalone_bypass = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: Full case-insensitive regex audit confirmed **zero** occurrences of paper title (`REALM`), authors (`Peicheng Wu`, `Zhenyu Bu`, `Runze Ma`, `Lin Du`), venue (`Journal of Neural Engineering`), DOI (`10.1088/1741-2552/aec6de`), arXiv ID (`2605.14867`), GitHub URL (`percyance`), dataset names (`makin`, `flint`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Binary weight file (`environment/student.f32`)**: Raw little-endian float32 stream; `strings` scan confirmed zero embedded metadata or provenance strings.
- **Task metadata & hygiene (`task.toml`, `tests/`, `solution/`)**:
  - `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
  - Zero local paths, usernames, or mirror URLs in `tests/` or `solution/`. Zero symlinks or stray hidden files in `tasks/bme-285-journalofneu-realm-retrospective-e/`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Couples two streaming 100 Hz intracortical neural-interface problems grounded in the upstream LFP architecture: (1) online 96-contact (12 × 8-bank) field recovery (`Recovery`) under non-stationary electrode degradation (time-varying contact gain/offset drift, common-reference pickup, bank polarization transients, impulsive spikes, unmarked stuck contacts, noise bursts, and NaN block outages), constrained by representation fidelity through the real frozen 4.86M-parameter 10-layer causal Mamba-2 LFP encoder (`Encoder.load().embed`); and (2) simultaneous causal planar motor velocity decoding (`Readout`) evaluated via upstream `r2_axes` plus hold-stability (`slow_error`) and kinematic smoothness (`change_error`). Not a JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Discipline**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU (`gpus = 0`).
  - Resource usage verified well within limits: total peak RSS across parent + both isolated workers = **`1810.84 MiB` (`1.77 GiB <= 3.0 GiB`)**, verifier wall time = **`38.12 s`** (`15.7×` headroom vs `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Anti-Shortcut & Isolation**:
  - `tests/grader.py` + `tests/worker.py` execute Stage 1 (`Recovery`) and Stage 2 (`Readout`) in separate subprocesses over dedicated binary `os.pipe()` descriptors (`pass_fds`), commit each tick `t = 0..499` before advancing, enforce stdout silence, verify exact SHA-256 digests of immutable files and `# EDIT BELOW` prefixes, compile pristine `Encoder` and `r2_axes` in the parent process, and test strict zero-lookahead causality (`diff == 0.0` on `t = 0..149` under divergent future `t = 150..219`), repeat determinism, extreme boundary stability, and sign-flip input sensitivity.
  - `CONTRACT.md` specifies the physical setup, interfaces, and metrics cleanly without leaking any closed-form algorithm recipe.
  - `solution/solve.sh` only patches below `# EDIT BELOW` in `core/encoder.py` and `core/probe.py`; `solution/encoder.py` and `solution/probe.py` are pure causal NumPy implementations with zero `/tests/` access or cheating.
- **100% Fairness & Headroom**:
  - Every checked requirement, coordinate/scaling convention, bound, formula, and unrounded inclusive cap is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. Zero host-load microbenchmarks.
  - All 6 pooled oracle headrooms lie cleanly in `16.11%–22.76%` (`>= 15%`), and all 6 worst-session headrooms lie in `20.42%–28.90%`.
- **Verified Wrong-Control Discrimination (`authoring/.../b-controls/`)**:
  - `nop`: `reward = 0.0` (`20/99`, fails F0, F2–F8).
  - `standalone_bypass`: `reward = 0.0` (`21/99`, fails F0, F2–F8).
  - `decoupled_static` (median-CAR + 0-fill + k=0 Ridge): `reward = 0.0` (`21/99`, fails F2–F8).
  - `strong_competent_baseline` (2-iter Huber-CAR + calibration PCA + 14-lag Ridge + causal EMA): `reward = 0.0` (`24/99`, fails all 6 regimes F2–F7 and all 6 pooled caps).
  - `ultra_strong_baseline` (3-lag AR + stuck/NaN filter + 5-iter Cauchy-Huber `[z, cm]` IRLS + 11-lag Ridge): `reward = 0.0` (`81/99`, fails all 6 regimes F2–F7 and 3 pooled caps: `feature_loss`, `slow_error`, `change_error`).

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

Inspected native Harbor 0.28.0 receipts directly under `synth/b-verify-jobs/bme-285-journalofneu-realm-retrospective-e-{oracle,nop}` (no redundant Harbor re-run needed; all task file mtimes `<= 2026-12-31 17:26:09+08` strictly precede Harbor start `17:31:14+08`, and both jobs share identical `task_checksum = 1a4c149d25a154bbad79cc7f4566c881f861914b71e46b1e28558092b19835df`):

| Run | `reward.txt` | `exception_info` | `reward_valid` | Hidden Cases | Elapsed | Total Peak RSS |
|---|---:|---|---|---:|---:|---:|
| Harbor `oracle` | **1.0** | `null` | `true` | **99 / 99** (`0` fail) | `38.12 s` | `1810.84 MiB` |
| Harbor `nop` | **0.0** | `null` | `true` | **20 / 99** (`79` fail) | `20.94 s` | `1802.41 MiB` |

### Ground-Truth Spot-Checks (`tests/grader.py` & `tests/phantom.py` vs `environment/CONTRACT.md`)
1. **Pristine Encoder `feature_loss` (`grader.py:536–544`)**: Verified `load_pristine_tools()` compiles `Encoder` strictly from the verified immutable prefix, loads `student.f32` in `.eval()` mode, selects 2 distinct test windows per session via `rng_pick.choice(6, size=2, replace=False)`, computes float32 forward passes promoted to float64, checks for zero norms (`inf` on zero norm), and computes `1.0 - np.mean(cos)`. Exact match with `CONTRACT.md`.
2. **Motor, Slow & Change Metrics + Caps (`grader.py:546–556, 40–55`)**: Verified `r2_axes(Y.reshape(-1, 2), V.reshape(-1, 2))` operates window-major in float32 internally and `motor_error = sqrt(max(0, 1 - mean_r2))` in float64; `slow_error` pools lanes, ticks, and both `(x, y)` components over `||V|| <= 0.75` in float64; `change_error` computes per-lane `E[:, 1:, :] - E[:, :-1, :]` without dividing by `dt`; all 12 pooled/session caps match `CONTRACT.md` identically with unrounded inclusive `<=`.
3. **Preprocessing & Extreme Boundary Guarantees (`phantom.py:139–144, 232–237`, `grader.py:483–501`)**: Verified `phantom.py` applies exact CAR + calibration population-std (`ddof=0`) standardization for `X`, per-axis calibration population-std scaling without centering for `V`, asserts no Inf and `>= 1` finite contact per tick, and `F1`'s extreme stress test (`95/96 NaN`, `±80` transients, zero-flatline) stays strictly within `CONTRACT.md`'s stated input guarantees.

---

## Final Decision

All mandatory audit gates pass with zero defects (`score = 96`). Approved for `ready_for_luna`.
