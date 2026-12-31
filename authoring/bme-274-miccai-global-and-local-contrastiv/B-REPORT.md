# Role B Blind Independent Verification Report — `bme-274-miccai-global-and-local-contrastiv`

## 1. Blind Pre-Check & Real-BME-Systems Audit
- **Day-1 Anonymity & Provenance**: Audited all public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/EmbeddingsReduction.py`, `environment/form_ed_ed_patches.py`, `environment/gating.py`, `environment/objectives.py`, `environment/smoke.py`). All 9 public SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs found in public files or hidden verifier files (`tests/`).
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""`), and requires no internet (`allow_internet = false`).
- **Real-BME-Systems Authenticity**: Confirmed genuine multimodal biomedical systems benchmark built directly on upstream cardiac ECG-CMR contrastive representation modules (`form_ed_ed_patches.py`, `EmbeddingsReduction.py`, `gating.py` `BeatWindows`, `objectives.py` `GlobalContrastiveLoss` and `LocalContrastiveLossOut`). No ambiguity or contradictions in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented inside `tasks/bme-274-miccai-global-and-local-contrastiv/tests/` (Harbor 0.28.0 main-container verifier architecture, no separate `tests/Dockerfile`):
- `test.sh` (`chmod +x`): Configures 2-thread CPU hygiene, creates `/logs/verifier`, runs `b_verify.py` under `timeout -k 10 575`, cleans up temp dirs via `trap cleanup EXIT`, and guarantees valid `results.json` and `reward.txt` (`0.0`) on crash or timeout.
- `b_verify.py`: Outer orchestrator & float64 grader that validates workspace file hashes (`gating.py`, `objectives.py`) and submission file rules (ordinary non-symlink files `<= 262144` bytes), verifies exact numerical equivalence (`max_abs_diff = 0.0`) between our phantom resampler and `gating.BeatWindows`, stages ONLY the 4 allowed files into a fresh isolated temp directory, executes `b_worker.py` in a clean subprocess, enforces all physical/geometric bounds, and evaluates all 12 sites in `torch.float64` via `objectives.GlobalContrastiveLoss(temperature=0.04)` and `objectives.LocalContrastiveLossOut(T=13, temperature=0.025, std=0.0)`.
- `b_worker.py`: Isolated candidate runner under `torch.no_grad()`, `torch.use_deterministic_algorithms(True)`, and 2 CPU threads. Captures stdout (failing on any emitted byte), verifies `nn.Module` hierarchy & no-arg constructors & anti-bypass equivalence between two-stage (`ECGHeartBeatRepresentation.forward` -> `EmbeddingsReduction.project`) and `EmbeddingsReduction.forward`, checks determinism and cross-site statelessness, executes a boundary/malformed-artifact stress probe and all 12 independent sites (`N = Q = 512` each) on fresh instances, and reports peak RSS and per-site timings.
- `b_phantom.py`: Independent biophysically grounded 12-lead ECG + midventricular short-axis cine phantom generator enforcing exact Einthoven/Goldberger limb relations on clean potentials, physiological Bazett repolarization timing (`t_T ~ (0.32 + delta) * sqrt(T_rr)`), QRS duration/S-trough morphology-size coupling, coupled regional hypokinesia & tardokinesia, subject-level chest attenuation, curving respiratory baseline wander (`0.24–0.42 Hz`), physical-time 50/60 Hz powerline hum, broadband EMG, 1–2 aberrant beats (PVCs / motion bursts), persistent poor-contact leads, site-level 3D orientation rotations & lead sensitivity spreads, and bank-to-query phenotype distribution shifts.

## 3. Hidden Verification Families (`50` Total Mandatory Checks)
1. `integrity_and_contract` (`9` checks): SHA-256 of `gating.py` and `objectives.py`, file type & `<= 262144` B size checks for `form_ed_ed_patches.py` and `EmbeddingsReduction.py`, `BeatWindows` operator equivalence, isolated worker execution, candidate import/API check, zero stdout output, and anti-bypass `forward` vs two-stage equivalence.
2. `determinism_and_resources` (`4` checks): Exact determinism across fresh instances, cross-site statelessness before/after Site 0, combined peak RSS `<= 3072 MiB`, and inner runtime `<= 575 s`.
3. `physical_geometric_bounds` (`13` checks): Extreme-artifact boundary stress probe (`rr in {145, 300}`, flatline lead, high-amplitude electrode pop spikes) plus all 12 scored sites (`638,976` predicted radii checked for CPU float32/float64, exact `[512, 13, 8]` shape, finiteness, `[4, 40]` mm, `R[k, s] <= R[0, s]`, `|dR_phase| <= 10` mm, `|dR_sector| <= 10` mm).
4. `regime_0_baseline_ref` (Sites `0, 1`): Multi-phenotype 50/60 Hz reference sites with wide physiological HR spread.
5. `regime_1_arrhythmia_aberrant` (Sites `2, 3`): Wide HR spread (`rr` across `[145, 300]`), high beat-to-beat HRV, and `78%–80%` subjects with 1–2 aberrant beats.
6. `regime_2_severe_artifacts` (Sites `4, 5`): Heavy 50/60 Hz powerline hum (`0.48–0.52 mV`), curving respiratory baseline wander (`0.68–0.72 mV`), EMG, and `55%–58%` persistent poor-contact leads.
7. `regime_3_orientation_sensitivity` (Sites `6, 7`): Large site 3D electrode orientation rotation (`20–22°`), wide lead sensitivity gain spread, and heavy subject chest attenuation.
8. `regime_4_phenotype_shift` (Sites `8, 9`): Bank-to-query covariate shift toward dilated cardiomyopathy (Site 8) and hypertrophic/hyperdynamic remodeling (Site 9) plus HR shift.
9. `regime_5_regional_dyssynchrony` (Sites `10, 11`): Shifted regional wall-motion asymmetry & localized mechanical dyssynchrony prevalence.
10. `contract_sla_binary_decision` (`12` checks): All 6 Mean and 6 Maximum inclusive bounds from `CONTRACT.md` evaluated in float64 across the 12 sites.

## 4. Independent Wrong-Control Discrimination Matrix
All control scripts are stored privately under `authoring/bme-274-miccai-global-and-local-contrastiv/b-controls/` (never inside `tasks/`) and were executed inside fresh `--rm --cpus=2` containers against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | `E` Mean / Max (`0.60 / 0.66`) | `F` Mean / Max (`2.09 / 2.54`) | `H` Mean / Max (`0.208 / 0.253`) | `V` Mean / Max (`0.091 / 0.106`) | `pat` Mean / Max (`2.66 / 3.22`) | `ph` Mean / Max (`0.54 / 0.612`) | Failed Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `control1_nop` | Untouched starter (`NotImplementedError`) | `0.0` | `10 / 50` | — | — | — | — | — | — | All 10 families |
| `control2_standalone_bypass` | Compilable bank-mean ignoring ECG waveforms | `0.0` | `26 / 50` | `2.587 / 2.796` | `7.952 / 8.899` | `0.633 / 0.693` | `0.326 / 0.339` | `8.248 / 8.486` | `1.001 / 1.087` | All 6 regimes + 12/12 SLAs |
| `control3_naive_mean_ridge` | Naive beat `.mean(dim=1)` + flattened Ridge + bounds | `0.0` | `26 / 50` | `1.456 / 1.613` | `6.582 / 7.037` | `0.361 / 0.400` | `0.240 / 0.263` | `4.337 / 4.684` | `0.660 / 0.709` | All 6 regimes + 12/12 SLAs |
| `control4_strong_competent` | Clean classical pipeline: beat median + linear baseline removal + smoothing + phase waveform + median RR + lead stats + PCA-64 + GCV Ridge + bounds | `0.0` | `28 / 50` | `1.010 / 1.212` | `3.913 / 4.556` | `0.304 / 0.365` | `0.164 / 0.184` | `2.913 / 3.277` | `0.516 / 0.569` | All 6 regimes + 10/12 SLAs (5 axes: `E, F, H, V, pat`) |
| `control5_amp_norm_krr` | Ultra-strong 8-lead physical-time 50/60 Hz notch + linear detrend + beat median + QRS-span amplitude norm + RBF+Linear KRR + bounds (lacks Bazett T-fit, quadratic baseline, poor-lead imputation, structured decoding) | `0.0` | `49 / 50` | `0.517 / 0.596` | `2.068 / 2.345` | `0.161 / 0.182` | `0.0925 / 0.1027` | `2.062 / 2.194` | `0.425 / 0.447` | `contract_sla_binary_decision` (`V_mean` fail; `F_mean` near boundary) |

All **5** independent wrong controls scored `0.0` (`wrong_controls_failed = 5`).

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via native `harbor run -e docker`:
- **`oracle` job (`bme-274-miccai-global-and-local-contrastiv-oracle`)**: `reward.txt = 1.0`, `50 / 50` checks passed, `0` Harbor exceptions.
  - Inner verifier wall time: `31.235 s` (`worker = 13.640 s`, Harbor total `60 s`); `verifier.timeout_sec = 600.0 s` (`19.2x` oracle verify time, well above `>= 4x`).
  - Combined peak RSS: `2166.22 MiB` (`<= 3072 MiB` 3 GiB budget).
- **`nop` job (`bme-274-miccai-global-and-local-contrastiv-nop`)**: `reward.txt = 0.0`, `10 / 50` checks passed, `0` Harbor exceptions, Harbor total `36 s`.

### Oracle SLA & Headroom Table (All 12 Continuous Bounds)
| Metric | Oracle Mean | Mean Limit | Mean Headroom | Oracle Max | Max Limit | Max Headroom | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| End-diastolic radius `E` (mm) | `0.4952` | `<= 0.60` | `+17.47%` | `0.5523` | `<= 0.66` | `+16.31%` | PASS |
| Fractional area change `F` (pp) | `1.7179` | `<= 2.09` | `+17.80%` | `1.9486` | `<= 2.54` | `+23.28%` | PASS |
| Regional displacement `H` (mm) | `0.1732` | `<= 0.208` | `+16.75%` | `0.1995` | `<= 0.253` | `+21.16%` | PASS |
| Radial increment `V` (mm/frame) | `0.0691` | `<= 0.091` | `+24.06%` | `0.0780` | `<= 0.106` | `+26.39%` | PASS |
| Patient loss `pat` (nats) | `2.0072` | `<= 2.66` | `+24.54%` | `2.2073` | `<= 3.22` | `+31.45%` | PASS |
| Phase loss `ph` (nats) | `0.4271` | `<= 0.54` | `+20.91%` | `0.4653` | `<= 0.612` | `+23.96%` | PASS |

All 12 continuous bounds exceed the `>= 15%` fair oracle headroom requirement (`+16.31%` to `+31.45%`), with binding axes centered in the `16%–24%` sweet spot.

## 6. Verdict
**`ready_for_c`** — Independent verifier, 5 wrong-control discriminations, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` double baseline all verified cleanly.
