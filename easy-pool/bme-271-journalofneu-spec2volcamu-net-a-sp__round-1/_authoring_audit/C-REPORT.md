# Role C Independent Engineering, Real-BME-Systems & Anonymity Audit (`bme-271-journalofneu-spec2volcamu-net-a-sp`, Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`  
**Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 vCPUs, 4096 MiB)

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Grounding Audit

| Check | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2025` (*Journal of Neural Engineering*, DOI `10.1088/1741-2552/ae15bf`, arXiv:2505.09521v2). |
| Full-text `paper.txt` (`>= 14,000` chars) | PASS | `authoring/.../paper.txt` exists on disk (symlink to prefetched manuscript), `56,769` bytes, full 16-page manuscript text. |
| Valid `paper.pdf` | PASS | `authoring/.../paper.pdf` exists on disk, valid `%PDF-` (PDF v1.7). |
| `PROVENANCE.md` mapping | PASS | Explicitly maps §§2.1, 2.2.1–2.2.3, 2.3 Eq (1), 3.1–3.6, 4–5 and Fig 1 / Tables 1 & 3 to pinned upstream files (`Spectrogram2fMRI.py`, `vmunet/vmunet.py`, `vmunet/vmamba.py`, `losses.py`, `process_data.py`, `data_cfg.py`, `utils.py`, `train_Spectrogram2fMRI.py`). |
| `upstream-repo/` pinned `head_sha` | PASS | `git -C authoring/.../upstream-repo rev-parse HEAD` == `ce9222c374a5a78f0818eb7c09e8c3799d4f11b7`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Critical-path upstream source integration | PASS | `environment/instrument.py` embeds upstream `MultiScaleConv` and `TimeSelfAttention` (`Spectrogram2fMRI.py`) in `Temporal`/`features()` and `Spatial.forward_corev0` (`vmunet/vmamba.py`) with a deterministic CPU `selective_scan_fn` in `maps()`/`volumes()`. Verifier enforces exact `instrument.py` SHA-256 (`f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a`), exact enclosing AST of `model.py`, and exact `1x` invocation of `{features, maps, volumes}` in `cascade_probe.py`. `standalone-bypass` fails `0.0` (`19/49`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Regex sweep across entire `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/`** covering paper title/abbreviations (`spec2vol`, `camu-net`, `vmamba`, `vmunet`), authors (`dongyi`, `shiyang`, `bin jiang`, `he yan`), venue (`journal of neural`), DOI/arXiv (`1741-2552`, `ae15bf`, `2505.09521`), repos/URLs (`hdy6438`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`, `doi:`), datasets (`noddi`, `cn-epfl`, `oddball`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), paths (`/data/shared`), domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task ID (`bme-271`): **0 matches (`CLEAN`)**.
- **Public handoff integrity**: All 7 public files in `tasks/.../` match their SHA-256 digests in `authoring/.../PUBLIC-HANDOFF.md` exactly.
- **Filesystem hygiene**: Zero symlinks, zero dotfiles, and zero `__pycache__` directories inside `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T07_NRE"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Audit

- **Container & resource discipline**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, preserves default root user, sets deterministic thread counts, runs 100% offline on CPU, and peaks at `1556.22 MiB` combined `VmHWM` (`parent 547.71 + restore 518.82 + calibrate 489.70 MiB <= 2304.0 MiB`, well within the `<= 3 GiB` limit).
- **Authentic biomedical computation**: Combines multi-run simultaneous EEG–fMRI inverse source recovery (per-run ring cap displacement `d in [-1, 1]`, per-region Gaussian spectral peak shifts `delta in [-1.25, 1.25]`, nonstationary overlapping coherent interference, sensor broadband offsets, heteroscedastic noise, unmarked transients, and up to 6 electrode dropouts/epoch) with fixed upstream neural time-frequency/attention (`features`) and 4-way Vision-Mamba spatial scan (`maps`) operators, plus nonlinear history-dependent network-load vascular gain (`H in {3..8}`, `k in [0.25, 0.52]`), double-Gaussian HRFs with rebound, directed ring vascular drainage (`p_r in [0.21, 0.41]`, `j_r in {(r-1)%6, (r+1)%6}`), and outlier-corrupted paired calibration volumes. Not a JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Oracle hygiene**: `solution/solve.sh` + `restore.inc` + `calibrate.inc` implement principled signal-processing and statistical inference purely from supplied inputs with zero `/tests/` references or shortcuts.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

Spot-checked four critical hidden assertions in `tests/` directly against `environment/CONTRACT.md`:

1. **Cap reseating & spectral peak shift (`tests/generator.py` vs `CONTRACT.md`)**:
   - `_ring_shifted_lead` implements `(1 - |d|) * lead[e, r] + |d| * lead[(e - sign(d)) mod 16, r]` with `d in [-1, 1]`.
   - `S_run` evaluates `exp(-0.5 * ((f - mu - delta) / sigma)^2)` for `f = 0..11`, `delta in [-1.25, 1.25]`, with no wrapping or renormalization. Exact match.
2. **Vascular gain, HRF kernel & directed ring drainage (`tests/generator.py` vs `CONTRACT.md`)**:
   - Evaluates `R = features(A_f32, spectra_f32)` then switches to `float64`; computes `load = sqrt(mean(R[:, :, :H]^2))` over `(6, H)`, `gain = 0.28 + 0.72 / (1 + exp((load - k) / 0.035))`, lags `25 - 2t` s with positive Gaussian normalized to unit discrete sum (`c in [6.5, 13.5]`, `w in [1.5, 3.5]`) minus rebound Gaussian (`c in [14.5, 24.5]`, `w in [2.5, 4.5]`, height `0.06–0.24 * max(p_pos)`), regional gain `[0.78, 1.22]`, simultaneous ring drainage `p_r in [0.21, 0.41]` to `(r ± 1) mod 6`, and global scaling `min(1, 3.8 / max(|C|))`. All 6×3 `(H, k-band)` cells are balanced across 18 subjects per regime. Exact match.
3. **Float64 scoring formulas & limits (`tests/scoring.py` & `tests/grade.py` vs `CONTRACT.md`)**:
   - `POOLED_LIMITS` (`0.264, 0.306, 0.175, 0.132, 0.0465`) and `REGIME_LIMITS` (`0.306, 0.347, 0.198, 0.149, 0.0523`) match `CONTRACT.md` identically, evaluated with strict `<=` (equality passes, no rounding/tolerance).
   - 3×3×3 zero-padded box SSIM divides by 27 using raw-moment population variance/covariance and `C1 = 0.01`, `C2 = 0.03`, aggregated over query tissue centers via `sqrt(max(0, mean(1 - SSIM)))`.
   - `Active` uses linear interpolation at `0.9 * (count - 1)` on sorted `|B|` with ties included (`>= q90`); `Quiet` evaluates `RMS(B_hat)` on `|B| <= 0.04`. Exact match.
4. **Execution boundary & interface probes (`tests/grade.py`, `tests/stage_worker.py`, `tests/cascade_probe.py` vs `CONTRACT.md`)**:
   - Separate persistent processes over dedicated inherited FDs (`--in-fd`, `--out-fd`) cleanly monitor FD 1 (`stdout`), mark input arrays read-only (`write=False`), enforce 30s ready / 45s read / 45s cascade deadlines, check `(24, 10)` cascade vs split agreement `<= 1e-5` and operator counts `== 1`, check `(48, 16)` determinism around a distractor `<= 1e-7`, and enforce `VmHWM` sum `<= 2304 MiB`. Exact match.
5. **No recipe leakage**: `CONTRACT.md` specifies the physical forward model and evaluation boundary cleanly without revealing the solver algorithm.
6. **Fair oracle headroom**: All 5 continuous metrics exceed `15%` headroom (`source +38.5%`, `volume +52.9%`, `structure +21.4%` pooled / `+22.7%` worst-regime, `active +28.3%` pooled / `+25.8%` worst-regime, `quiet +39.3%`), with zero host-load microbenchmarks.
7. **Round-1 discrimination**: Verified `authoring/.../b-controls/r1_blind/control_matrix_results.jsonl` confirming all 8 controls fail `0.0`: `nop` (`6/15`), `standalone_bypass` (`19/49`), `ctrl3_decoupled_naive` (`14/49`), `ctrl4_strong_competent_baseline` (`14/49`), `a-controls/strong_competent_baseline` (`38/49`, failing all 6 regimes on `active` and 3 regimes on `structure`), `a-controls/per_run_nominal_cap` (`20/49`, failing all 6 regimes), `a-controls/decoupled_or_static` (`21/49`, failing all 6 regimes), and the archived Round-0 winning rollout `a-controls/r0_winner` (`16/49`, failing all 6 regimes across all 5 metrics).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Inspected actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `2026-12-31T08:22:05Z–08:23:15Z`, strictly after the latest file modification in `tasks/` at `16:21:48 +08:00`, identical `task_checksum = 7031785b991f0e12fcece4f969fcf67c7249eb7725922e9415f440956550b6b7`):

- **Oracle (`bme-271-journalofneu-spec2volcam__sndNWfT`)**:
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `n_errored_trials: 0`
  - `verifier/results.json`: `49/49` cases passed across all 9 families (integrity/boundary, 6 hidden regimes × 18 subjects, pooled SLAs, resource/cleanliness), `elapsed_sec = 28.12s` (`21.3x` under 600s timeout), `VmHWM = 1556.22 MiB <= 2304.0 MiB`.
- **Nop (`bme-271-journalofneu-spec2volcam__er3zyHm`)**:
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `n_errored_trials: 0`
  - `verifier/results.json`: `6/15` passed (`9` failed cleanly on `NotImplementedError`), `elapsed_sec = 4.929s`.

---

## 6. Final Verdict

All hard gates pass with zero real defects and strong Round-1 engineering quality. Approved as **`ready_for_luna`** (`score = 96`).
