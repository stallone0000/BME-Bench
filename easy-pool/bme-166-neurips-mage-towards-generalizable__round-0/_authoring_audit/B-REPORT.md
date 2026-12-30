# Role B Independent Blind Verification Report — `bme-166-neurips-mage-towards-generalizable`

## 1. Blind Independence & Pre-Check Audit
- **Strict Blindness**: Designed and froze the complete independent hidden verifier (`tests/test.sh`, `tests/hidden_grader.py`, `tests/receiver_worker.py`, `tests/regimes.py`) strictly from agent-visible contract files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or any Role A authoring artifacts.
- **Day-1 Anonymity & Provenance**: Zero leaks of paper title, authors, venue, DOI, arXiv, GitHub URLs, usernames, hostnames, internal paths, or mirror domains across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All public file SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Docker Base & Permissions**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP env vars, and requires zero internet access.
- **Real-BME-Systems Authenticity**: Verified genuine biomedical systems inverse problem directly coupled to the real upstream multi-scale scalp EEG neural front-end (`MultiScalePatchEmbedding` with 3-scale temporal Conv1d/GroupNorm/GELU/LayerNorm + rfft magnitude spectral branch, `ChannelTimeSignalEncoder`, and `SignalAggregator`, 662,745 frozen parameters). The problem requires inverting the frozen multi-scale neural encoder composed with a blockwise 5-tap smoothing filter under 40% burst erasures, exact `0.5–75 Hz` DFT bandlimit constraints (118-dimensional nullspace per 800-sample lead), unequal telemetry precision, and structured packet damage (2 of 11 high-precision packets per 1-second block + 10–20% low-precision packets).
- **Contract Consistency**: No ambiguities, contradictions, or undocumented tie-breaks in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-166-neurips-mage-towards-generalizable/tests/`)

### Isolation & Anti-Bypass Architecture
- **Two-Process Verification**:
  - `hidden_grader.py` (Process 1) verifies exact SHA-256 checksums of `instrument.py`, `layout.json`, `frozen.bin`, and the exact byte prefix of `backbone.py` through `    # Receiver extension` (34,822 bytes). It constructs an untouched reference `Instrument(800)` from the verified prefix alone without ever importing or executing candidate code.
  - `receiver_worker.py` (Process 2) runs sequentially via interactive stdin/stdout IPC (one temporary input `.npz` written and immediately unlinked per call, zero lookahead across regimes). It verifies `type(device.patch_embed) is backbone.MultiScalePatchEmbedding`, checks byte-exact SHA-256 immutability of all model parameters/buffers before, during, and after calls, verifies byte-exact input non-mutation (`received`, `indices`, `side`, `sigma`), and tracks `ru_maxrss` against the `3 GiB` (`3072 MiB`) limit.
  - A short pre-check subprocess runs a `B=1` realistic noisy/damaged case twice to verify interface, recording integrity, non-mutation, and CPU determinism (`det_max_diff <= 1e-6`), followed by ONE main graded receiver process executing all 12 `B=3` clinical regimes sequentially.
- **Grader Output & Cleanup**: `test.sh` enforces single-thread execution, cleans temporary directories via `trap cleanup EXIT`, handles candidate crashes/timeouts gracefully, and always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 16/16 checks pass, else `0.0`).

### 7 Independent Hidden Families (16 Total Checks)
1. **`F1_epileptiform`** (`R01`, `R02`):
   - `R01` (`focal_interictal_spikes`): Focal temporal/frontal dipole spikes (25–55 ms) + slow after-waves, `K=(16,20,24)`, `sigma_hi=5.0e-6` (`R=0.79`), `p_dam=0.18`, `burst_4_6`.
   - `R02` (`generalized_spike_wave`): Bilateral synchronous ~3 Hz spike-and-wave discharges, `K=(24,32,40)`, `sigma_hi=6.1e-6` (`R=0.97`), `p_dam=0.14`, `straddle_6_10`.
2. **`F2_rhythms`** (`R03`, `R04`):
   - `R03` (`alpha_beta_chirp_spindle`): Drifting AM occipital alpha chirps + central 12–15 Hz sleep spindles + frontal beta, `K=(20,28,36)`, `sigma_hi=5.5e-6` (`R=0.87`), `p_dam=0.12`, `three_6_8`.
   - `R04` (`theta_gamma_pac_mu_erd`): Phase-amplitude coupled theta-gamma + mu rhythm with ERD suppression, inverted scale widths `K=(32,24,20)`, `sigma_hi=6.9e-6` (`R=1.10`), `p_dam=0.19`, `five_4`.
3. **`F3_sleep_icu`** (`R05`, `R06`):
   - `R05` (`k_complex_slow_wave`): Slow-wave delta + sharp K-complexes + vertex sharp waves + trailing spindles, `K=(28,36,48)`, `sigma_hi=5.8e-6` (`R=0.92`), `p_dam=0.15`, `straddle_6_10`.
   - `R06` (`burst_suppression_icu`): High-kurtosis ICU burst-suppression alternating quiescent and broadband burst epochs, `K=(20,24,32)`, `sigma_hi=6.4e-6` (`R=1.02`), `p_dam=0.17`, `three_6_8`.
4. **`F4_spectral`** (`R07`, `R08`):
   - `R07` (`high_beta_gamma_active`): Elevated 24–64 Hz temporal/frontal high-beta/gamma bursts stressing 5-tap filter attenuation, `K=(40,44,52)`, `sigma_hi=5.1e-6` (`R=0.81`), `p_dam=0.20`, `five_4`.
   - `R08` (`steep_slowing_anesthesia`): Steep aperiodic slowing (`1/f^1.85` amplitude) + anteriorized frontal alpha, `K=(16,24,36)`, `sigma_hi=7.4e-6` (`R=1.17`), `p_dam=0.11`, `three_6_8`.
5. **`F5_artifacts`** (`R09`, `R10`):
   - `R09` (`ocular_blink_alpha`): Asymmetric frontal blink/saccade transients + posterior alpha, `K=(24,28,32)`, `sigma_hi=6.0e-6` (`R=0.95`), `p_dam=0.16`, `burst_4_6`.
   - `R10` (`electrode_pop_het_snr`): Heterogeneous channel noise + damped sharp electrode-pop transients, max bandwidth `K=(48,52,56)`, `sigma_hi=5.3e-6` (`R=0.84`), `p_dam=0.10`, `five_4`.
6. **`F6_adversarial`** (`R11`, `R12`):
   - `R11` (`boundary_straddle_unsort`): Bursts straddling every 50-sample and 200-sample block boundary + asymmetric unsorted indices `K=(56,16,44)`, `sigma_hi=6.6e-6` (`R=1.05`), `p_dam=0.18`, `straddle_6_10`.
   - `R12` (`coincident_homologous`): Simultaneous identical missingness masks across left/right homologous channel pairs + full-band multi-source mix, `K=(20,40,28)`, `sigma_hi=5.6e-6` (`R=0.89`), `p_dam=0.13`, `burst_4_6`.
7. **`F7_integrity_system`** (4 checks):
   - `F7_frozen_files_integrity`: Exact SHA-256 verification of `instrument.py`, `layout.json`, `frozen.bin`, and `backbone.py` prefix.
   - `F7_interface_and_determinism`: `B=1` interface, recording integrity, input non-mutation, class/state immutability, and exact determinism (`det_max_diff = 0.0 <= 1e-6`).
   - `POOLED_12_REGIMES`: Arithmetic mean across all 12 regimes against all 5 pooled ceilings simultaneously.
   - `F7_runtime_state_and_memory`: Class check, state immutability, input non-mutation, and peak RSS `<= 3072 MiB`.

---

## 3. Native Harbor 0.28.0 Double Baseline Results

- **Harbor `oracle`**: `reward.txt = 1.0`, `16/16 pass`, `0` exceptions, total verifier wall time = **26.18 s** (`verifier.timeout_sec = 600.0 s` = **22.9×** margin, far exceeding `>= 4×`), peak RSS = **593.75 MiB** (`<= 3072 MiB`), `det_max_diff = 0.0`.
- **Harbor `nop`**: `reward.txt = 0.0`, `1/16 pass` (`15/16 fail`), `0` exceptions, verifier wall time = **5.39 s**.

### Pooled Oracle Headroom Table
| Metric | Oracle Pooled | Pooled Ceiling | Oracle Headroom | Status |
|---|---:|---:|---:|---|
| Voltage | `0.0000679` | `0.0000980` | **+30.7%** | PASS |
| Slope | `0.0000301` | `0.0000470` | **+36.0%** | PASS |
| Rhythm | `0.0000256` | `0.0000380` | **+32.6%** | PASS |
| Local Peak | `0.0001973` | `0.0002650` | **+25.6%** | PASS |
| Representation (binding) | `0.0000211` | `0.0000255` | **+17.3%** | PASS |

### Per-Regime Oracle Summary (`R`-scaled against base ceilings)
| Regime | Family | `R` | Runtime (s) | Min Axis Headroom | Status |
|---|---|---:|---:|---:|---|
| `R01` | `F1_epileptiform` | 0.79 | 1.23 | +28.9% | PASS |
| `R02` | `F1_epileptiform` | 0.97 | 1.58 | +35.5% | PASS |
| `R03` | `F2_rhythms` | 0.87 | 1.41 | +41.0% | PASS |
| `R04` | `F2_rhythms` | 1.10 | 1.41 | +25.2% | PASS |
| `R05` | `F3_sleep_icu` | 0.92 | 1.70 | +29.2% | PASS |
| `R06` | `F3_sleep_icu` | 1.02 | 1.35 | +45.8% | PASS |
| `R07` | `F4_spectral` | 0.81 | 2.05 | +32.7% | PASS |
| `R08` | `F4_spectral` | 1.17 | 1.66 | +35.0% | PASS |
| `R09` | `F5_artifacts` | 0.95 | 3.15 | +23.4% | PASS |
| `R10` | `F5_artifacts` | 0.84 | 2.22 | +23.1% | PASS |
| `R11` | `F6_adversarial` | 1.05 | 1.86 | +33.5% | PASS |
| `R12` | `F6_adversarial` | 0.89 | 1.52 | +34.3% | PASS |

Every continuous SLA has `>= 15%` fair oracle headroom (pooled binding axis `representation` at `17.3%`, per-regime minimum at `23.1%`).

---

## 4. Independent Wrong-Control Discrimination Matrix (5 Controls)

All 5 independent wrong controls (stored privately in `authoring/bme-166-neurips-mage-towards-generalizable/b-controls/`) were executed in isolated `--rm` containers against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Pooled Voltage | Pooled Slope | Pooled Rhythm | Pooled Peak | Pooled Rep | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Harbor)** | Reference solution | **1.0** | **16 / 16** | **0.0000679** | **0.0000301** | **0.0000256** | **0.0001973** | **0.0000211** | **26.18** |
| **Control 1 (`nop`)** | Untouched starter (`NotImplementedError`) | **0.0** | 1 / 16 | N/A | N/A | N/A | N/A | N/A | 3.0 |
| **Control 2 (`standalone_bypass`)** | Exact 0.5–75 Hz bandlimit + `1/f` Tikhonov interpolation (ignores frozen neural front-end & side stream) | **0.0** | 3 / 16 | 0.220761 (2253×) | 0.054868 (1167×) | 0.097405 (2563×) | 0.508787 (1920×) | 0.094102 (3690×) | 9.4 |
| **Control 3 (`decoupled_l2`)** | Exact bandlimit nullspace + 5-tap filter + frozen `MultiScalePatchEmbedding` + `1/sigma^2` L2 L-BFGS (ignores packet damage) | **0.0** | 3 / 16 | 0.363519 (3709×) | 0.148983 (3170×) | 0.149333 (3930×) | 1.048193 (3955×) | 0.127418 (4997×) | 43.5 |
| **Control 4 (`strong_competent`)** | Full 118-DOF bandlimit nullspace + `1/f` init + exact 5-tap filter + frozen `MultiScalePatchEmbedding` + 2-stage coarse-to-fine packet-level Cauchy robust L-BFGS | **0.0** | 3 / 16 | 0.028012 (286×) | 0.009068 (193×) | 0.013055 (344×) | 0.079499 (300×) | 0.010606 (416×) | 114.7 |
| **Control 4b (`strong_irls_gn`)** | Float64 exact Jacobian (`torch.func.jacrev`) Gauss-Newton + adaptive word-level Huber IRLS on 118-DOF bandlimit nullspace (without coarse basin + 2-of-11 packet pruning) | **0.0** | 3 / 16 | 0.212127 (2165×) | 0.093012 (1979×) | 0.082315 (2166×) | 0.617075 (2329×) | 0.069100 (2710×) | 54.2 |

All 5 wrong controls fail decisively (`reward = 0.0`, failing all 12 clinical regimes across all 6 clinical families + pooled SLAs by 193× to 4997×).

## 5. Docker & Workspace Hygiene
- Verification image `bmebench-b-bme-166-neurips-mage-towards-generalizable:verify` removed after control runs.
- All containers launched with `--rm`.
- Zero control artifacts or `__pycache__` left inside `tasks/bme-166-neurips-mage-towards-generalizable/`.
- Verdict: **`ready_for_c`**.
