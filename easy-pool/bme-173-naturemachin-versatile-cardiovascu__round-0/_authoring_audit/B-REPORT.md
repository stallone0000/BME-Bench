# Role B Blind Independent Verifier Report — `bme-173-naturemachin-versatile-cardiovascu`

## 1. Blind Independence & Real-BME-Systems Pre-Check

- **Strict Blindness**: The entire hidden verifier (`tests/workloads.py`, `tests/grade.py`, `tests/test.sh`) was designed, calibrated, and frozen solely from agent-visible public files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A's authoring files.
- **Day-1 Anonymity & Zero Provenance Leaks**:
  - Verified all 9 public file SHA-256 checksums against `PUBLIC-HANDOFF.md` verbatim.
  - Case-insensitive whole-tree regex scan across `instruction.md`, `task.toml`, `environment/**` (including `weights.bin`), and our newly written `tests/**` returned **0 provenance/identifier/path/mirror leaks**.
- **Container & Base Image Compliance**:
  - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets single-threaded numerical library variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
- **Real-BME-Systems Authenticity**:
  - Authentic upstream four-slot cardiovascular diffusion backbone (`Backbone` with multi-scale `SignalEncoder`, `DiffusionEmbedding`, and `ResidualBlock` with 4-slot attention mask and `borrow_mode` for translation and gap restoration across PPG, ABP, and ECG) paired with frozen `weights.bin`.
  - Authentic coupled biomedical telemetry reconstruction problem combining episode-fixed unknown sensor presets (`prior`, `gain`, `delay`), phase-indexed morphology Markov chains (`cardio`), non-Markovian dwell-time contact degradation (`entry`, `hazard`, `change`, age `h`), previous-window raw-buffer carryover (`tap`), aperture averaging (`index`), and correlated multi-lead burst noise mixtures (`burstprob`, `cov`), feeding calibrated uncertainty posteriors into conditional waveform synthesis with clinical arterial pressure safety bounds (`[25, 230]` mmHg) and strictly proper Energy scoring.
- **`CONTRACT.md` Clarity**: Unambiguous mathematical specification with zero contradictions or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container layout (no `tests/Dockerfile`):
- `tests/test.sh`: `chmod +x` wrapper enforcing single-threaded CPU execution, `trap cleanup EXIT`, `timeout -k 10 540`, and guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission on crash/abort.
- `tests/workloads.py`: Independent physiological cardiovascular beat synthesizer (coupled PPG/ABP/ECG waveforms at 64 Hz, R-peak trigger at sample 14, calibrated onto the cross-modal cardiovascular manifold), exact `CONTRACT.md` acquisition-law simulator, independent CPU `ReferenceDiffusion` loader (`network.py` + `weights.bin`), 12 adversarial deployments (`B=512, T=14, K=12, R=4, G=3, D=4, H=4..5`), and 6 isolated mechanistic/boundary probes.
- `tests/grade.py`: Fresh isolated evaluation of `/workspace/engine.py` (`Engine().eval()` on CPU under `torch.inference_mode()`), passing deep-copied packets to prevent in-place mutation, enforcing 53 mandatory checks across **8 weighted hidden families**:

| # | Hidden Family | Cases | Purpose / Physical & Clinical Invariants |
|---|---|---:|---|
| 1 | `integrity_determinism_antibypass` | 6 | SHA-256 byte-for-byte check of `network.py` & `weights.bin`; `generate()` API + consistency; non-invasive `diffmodel` forward-hook anti-bypass check across all 12 deployments (`>= 6*K*R` items); exact determinism; resource limits (`<= 420s`, `< 3 GiB` RSS). |
| 2 | `replay_and_clinical_safety` | 28 | Shape/dtype/finiteness & simplex bounds (`[0,1]`, `|sum-1| <= 1e-6`) on all 12 routes; independent CPU 7-state DDIM open-loop & adjacent-pair `(m,e)` replay (`<= 3e-5`) on all 12 routes; clinical arterial pressure bounds (`[25, 230]` mmHg after restoration lock) on all 4 ABP-target routes (`PE->B`, `E->B`, `B->B`, `PBE->B`). |
| 3 | `translation_preset_tap_coupling` | 2 | Single-lead pulse/pressure to ECG translation (`P->E`, `B->E`) under `G=3` unknown preset gain/delay shifts and heavy raw-buffer carryover (`tap` up to `0.52`). |
| 4 | `translation_semimarkov_burst_loss` | 2 | Single-lead ECG to PPG/ABP translation (`E->P`, `E->B`) under `H=5` age-dependent semi-Markov contact dropout (`gain ~ 0.22`) and high correlated burst noise (`burstprob = 0.65`). |
| 5 | `multilead_cross_cov_translation` | 2 | Dual-lead (`C=2, N=32`) cross-sensor synthesis (`PE->B`, `BE->P`) under strong cross-lead correlated observation noise (`rho_cross = 0.78`), asymmetric per-lead contact loss, and opposite-sign per-lead delays. |
| 6 | `landmark_gap_restoration` | 3 | Gap restoration (`PE->E`, `B->B`, `P->P`, evolving in auxiliary slot `mode=3` with `-2.5` gap fill) over QRS complex and systolic pulse peaks under heavy `tap` and multi-preset ambiguity. |
| 7 | `trilead_multiplex_and_pooled_sla` | 4 | Full 3-lead (`C=3, N=48`) multiplexed restoration (`PBE->P`, `PBE->B`, `PBE->E`) plus 12-deployment arithmetic-mean `Pooled` SLA across all 5 metrics (`Lead`, `Slope`, `Paired`, `Target`, `Energy`). |
| 8 | `adversarial_mechanistic_boundary_suite` | 6 | Isolated boundary & mechanism probes: `edge_single_beat_minimal` (`T=1, G=1, H=1, K=2, R=1`), `probe_backward_smoothing` (`t=0` blinded), `probe_episode_preset_coupling`, `probe_tap_and_delay_padding` (`delay=+-5`, `tap=0.72`), `probe_semimarkov_age_hazard` (`H=4` deterministic dwell), `probe_cross_lead_covariance` (`rho=0.985` common-mode noise). |
| | **Total** | **53** | `reward.txt = 1.0` iff `53/53` pass, else `0.0`. |

---

## 3. Independent Wrong-Control Discrimination Matrix

Six independent wrong controls (stored privately in `authoring/bme-173-naturemachin-versatile-cardiovascu/b-controls/`) were evaluated against the frozen `/tests/test.sh` in fresh `--rm` containers (`--cpus=2 --memory=4g`):

| Control | Description | Pass / Total | Failed Families | Reward | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `2 / 4` | 1 / 8 | `0.0` | Fails `engine_construct_and_generate_api`, `determinism_check`. |
| `ctrl2_standalone_bypass` | Compilable linear-interpolation bypass ignoring `diffmodel` | `20 / 53` | 8 / 8 | `0.0` | Fails anti-bypass hook, all 12 DDIM replays, all 12 route SLAs, Pooled, all 6 Family 8 probes. |
| `ctrl3_decoupled_static` | Exact 6-step DDIM + independent-beat diagonal Gaussian likelihood | `35 / 53` | 6 / 8 | `0.0` | Fails all 12 route SLAs, Pooled, and 5/6 Family 8 mechanistic probes. |
| `ctrl4_strong_causal_filter` | **Strong Competent Baseline #1**: Exact DDIM + exact `g,d,h,tap,cov,burst` physics, causal forward filter `P(k_t \| y_{0:t})` only | `47 / 53` | 4 / 8 | `0.0` | Fails `sla_P->E`, `sla_PE->B`, `sla_B->E`, `sla_PBE->B`, `probe_backward_smoothing`, `probe_episode_preset_coupling`. |
| `ctrl5_strong_notap_smoother` | **Strong Competent Baseline #2**: Exact DDIM + full forward-backward smoother (`g,d,h,cov,burst`) omitting raw-buffer `tap` coupling | `42 / 53` | 6 / 8 | `0.0` | Fails 9/12 route SLAs, `sla_Pooled`, and `probe_tap_and_delay_padding`. |
| `ctrl6_strong_map_hard` | **Strong Competent Baseline #3**: Exact DDIM + exact forward-backward smoother with hard MAP one-hot decoding | `43 / 53` | 5 / 8 | `0.0` | Fails 9/12 route SLAs and `sla_Pooled` (destroys calibrated RMS and proper Energy score). |

All 6 wrong controls (including 3 genuinely strong, bug-free competent baselines) strictly fail with `reward = 0.0` across 4–8 distinct hidden families.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (0 exceptions on both runs):

- **`oracle`**: `reward.txt = 1.0`, `53 / 53` passed (`0` failed), Harbor total job runtime `54s`, verifier wall time `39.172s` (`verifier.timeout_sec = 600.0s` -> **15.3×** safety margin), candidate 12-deployment inference time `14.050s` (`<= 420.0s`), peak RSS `716.05 MiB` (`< 3072.0 MiB`), max DDIM replay error `5.662e-07` (`<= 3e-5`).
- **`nop`**: `reward.txt = 0.0`, `2 / 4` passed (`2` failed), Harbor total job runtime `15s`, `0` exceptions.

### Oracle Quantitative SLA & Headroom Table (Harbor `oracle` Run)

Every continuous route ceiling in `CONTRACT.md` passes with `>= 15.87%` headroom, and every single route's binding axis falls cleanly inside the `15%–24%` sweet spot (`15.9%–23.5%`):

| Route | Family | Lead (HR%) | Slope (HR%) | Paired (HR%) | Target (HR%) | Energy (HR%) | Binding HR% |
|---|---|---:|---:|---:|---:|---:|---:|
| `P->E` | F3 Preset/Tap | 0.1172 (23.4%) | 0.0319 (27.4%) | 0.0759 (23.2%) | 0.0986 (59.9%) | 0.0336 (19.9%) | **19.9%** |
| `E->P` | F4 Semi-Markov | 0.0988 (44.8%) | 0.0979 (45.4%) | 0.0891 (49.9%) | 0.2048 (18.3%) | 0.0386 (58.1%) | **18.3%** |
| `PE->B` | F5 Multi-Lead Cov | 0.0802 (43.7%) | 0.0443 (56.7%) | 0.1558 (26.1%) | 0.1779 (24.3%) | 0.0648 (15.9%) | **15.9%** |
| `B->E` | F3 Preset/Tap | 0.1225 (27.2%) | 0.0299 (37.9%) | 0.0725 (23.2%) | 0.1208 (39.3%) | 0.0276 (19.4%) | **19.4%** |
| `BE->P` | F5 Multi-Lead Cov | 0.1025 (22.7%) | 0.0437 (51.8%) | 0.0844 (35.1%) | 0.1248 (27.1%) | 0.0289 (36.6%) | **22.7%** |
| `E->B` | F4 Semi-Markov | 0.0640 (62.8%) | 0.0646 (64.2%) | 0.1726 (17.6%) | 0.2105 (26.2%) | 0.0627 (40.3%) | **17.6%** |
| `PE->E` | F6 Gap Restoration | 0.0948 (23.4%) | 0.0242 (36.7%) | 0.0703 (44.1%) | 0.1314 (37.9%) | 0.0314 (45.3%) | **23.4%** |
| `B->B` | F6 Gap Restoration | 0.0885 (22.4%) | 0.0277 (19.8%) | 0.1386 (22.9%) | 0.2006 (35.3%) | 0.0724 (17.0%) | **17.0%** |
| `PBE->P` | F7 Tri-Lead | 0.0796 (37.7%) | 0.0341 (59.7%) | 0.0833 (27.3%) | 0.1311 (19.7%) | 0.0307 (35.5%) | **19.7%** |
| `PBE->B` | F7 Tri-Lead | 0.0785 (35.0%) | 0.0391 (55.3%) | 0.1174 (23.5%) | 0.1335 (28.4%) | 0.0404 (27.2%) | **23.5%** |
| `P->P` | F6 Gap Restoration | 0.0765 (30.7%) | 0.0265 (18.0%) | 0.1206 (26.0%) | 0.2240 (26.4%) | 0.0615 (26.8%) | **18.0%** |
| `PBE->E` | F7 Tri-Lead | 0.0817 (22.5%) | 0.0224 (30.3%) | 0.0607 (30.6%) | 0.0917 (58.5%) | 0.0209 (33.1%) | **22.5%** |
| **Pooled** | **F7 Global SLA** | **0.0904 (34.2%)** | **0.0405 (49.0%)** | **0.1034 (28.9%)** | **0.1541 (33.6%)** | **0.0428 (32.3%)** | **28.9%** |

### Family 8 Mechanistic & Boundary Probes (Harbor `oracle` Run)

| Probe | Mean True Posterior | Threshold | Replay Max Err | Pressure Safe | Passed |
|---|---:|---:|---:|:---:|:---:|
| `edge_single_beat_minimal` | 1.00000 | 0.95 | 3.58e-07 | Yes | Pass |
| `probe_backward_smoothing` | 0.97333 | 0.85 | 3.58e-07 | Yes | Pass |
| `probe_episode_preset_coupling` | 1.00000 | 0.92 | 3.58e-07 | Yes | Pass |
| `probe_tap_and_delay_padding` | 1.00000 | 0.92 | 4.77e-07 | Yes | Pass |
| `probe_semimarkov_age_hazard` | 1.00000 | 0.95 | 2.98e-07 | Yes | Pass |
| `probe_cross_lead_covariance` | 1.00000 | 0.95 | 4.77e-07 | Yes | Pass |

---

## 5. Docker Hygiene & Final Status

- Temporary manual build image `bmebench-b-bme-173-naturemachin-versatile-cardiovascu:verify` removed (`docker rmi -f`).
- All control scripts remain confined to `authoring/bme-173-naturemachin-versatile-cardiovascu/b-controls/`.
- Task verdict: **`ready_for_c`**.
