# Role B Blind Independent Verification Report — `bme-211-neurips-s-2-m-former-spiking-symme` (Round 2)

## 1. Pre-Check: Blind Independence, Anonymity & BME Systems Authenticity
- **Blind design**: The complete hidden verifier (`tests/workloads.py`, `tests/verify.py`, `tests/test.sh`, `tests/frozen_circuit.py`, `tests/frozen_receive.py`) was designed and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before ever inspecting `solution/` or prior-round authoring artifacts.
- **Day-1 anonymity & provenance audit**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found across `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. All 7 SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Docker & base image audit**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and retains default root user.
- **BME systems authenticity**: Authentic wearable auditory EEG inverse estimation & uncertainty propagation problem coupled directly to the frozen four-step spiking dual-stream temporal/spectral neural network (`DualBlock.observe` in `circuit.py`). No regression to toy stdin/stdout or generic tabular ML.
- **Contract audit**: `CONTRACT.md` is unambiguous and mathematically self-consistent across acquisition physics, interface/serialization limits, resource budgets, onset intervals, and all 42 unrounded inclusive acceptance bounds.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
The verifier runs inside the Harbor 0.28.0 main container (`/tests/test.sh`) with `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, cleans up temporary directories via `trap cleanup EXIT` and Python `try/finally`, keeps ground truth strictly in verifier memory (never written to disk while `receive.py` runs), and evaluates returned histories exclusively through an independent frozen copy (`/tests/frozen_circuit.py`).

### Test Families (`55` Mandatory Checks across `10` Families)
1. **`integrity_and_anti_bypass` (3 checks)**:
   - Byte-for-byte SHA-256 equality of `/workspace/receive.py` vs `/tests/frozen_receive.py`.
   - Byte-for-byte equality of `/workspace/circuit.py` up to and including `# Editable receiver starts here\n`.
   - AST anti-tamper check confirming none of the frozen classes/functions (`Charge`, `Pulse`, `Filter`, `conv`, `Gate`, `Local`, `Guide`, `Coactivity`, `DualBlock.__init__/forward/observe`) are redefined, rebound, or monkey-patched below the marker.
2. **`interface_probes_and_determinism` (7 checks)**:
   - Isolated subprocess execution of `receive.py` on 3 short probes (`N=128` drop `0.0`, `N=256` drop `0.15`, `N=256` drop `0.08`, guards on `[0,1,N-2,N-1]`, no fragment erasures) plus an exact repeat of probe 3 on a fresh `DualBlock`.
   - Timeout `<= 90.0 s`, Linux kernel peak RSS (`os.wait4` `ru_maxrss`) `<= 1536 MiB`.
   - Per-probe serialization allowance (`<= raw_bytes + 4096`, `allow_pickle=False`), float64 dtype/shape, finiteness, bounds (`healthy in [0,1]`, `mean/paths in [-32,32]`), and arithmetic mean agreement (`<= 1e-8`).
   - Exact repeatability between probe 3 and its repeat (`max_abs <= 1e-10` on `mean`, `healthy`, and optimal bipartite matching over all 8 whole paths).
3. **`scored_batch_execution_and_contracts` (3 checks)**:
   - Separate isolated subprocess execution of `receive.py` on 60 scored recordings (`N=1536`, opaque shuffled filenames `rec_00.npz`..`rec_59.npz`), timeout `<= 480.0 s`, Linux peak RSS `<= 1536 MiB`.
   - Full contract/serialization/bounds/mean-agreement validation across all 60 recordings.
4–9. **Six Independent Acquisition Regimes (36 checks — 6 losses × 6 regimes, 10 recordings each)**:
   - `regime_slow_reference_motion` (`rho in [0.90, 0.95]`, `p_frag=0.60`)
   - `regime_low_gain` (`gain_probs=[0.55, 0.30, 0.15]`, `p_frag=0.60`)
   - `regime_asymmetric_bridges` (asymmetric bridge weights/priors, `p_frag=0.60`)
   - `regime_blink_and_mains_surge` (episodic ocular blink & 50/60 Hz mains surges, `p_frag=0.60`)
   - `regime_intermittent_link` (`p_frag=0.80`, `p_drop in [0.11, 0.15]`)
   - `regime_broadband_pickup` (`rho in [0.12, 0.25]`, `p_frag=0.60`)
10. **`pooled_acceptance` (6 checks)**:
   - Unweighted average across all 6 regime means compared unrounded `<=` against pooled ceilings for `F, M, C, E, S, U`.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `55/55` pass (`0` fail), **`0` exceptions**, **`oracle_verify_sec = 58.59 s`** (`verifier.timeout_sec = 600.0 s` is **`10.24×`** oracle verify time, exceeding `>= 4×`).
  - Probes subprocess: `3.87 s`, peak RSS `655.17 MiB <= 1536 MiB`.
  - Scored subprocess: `42.78 s`, peak RSS `723.27 MiB <= 1536 MiB`.
- **Harbor `nop`**: `reward.txt = 0.0`, `5/55` pass (`50` fail), **`0` exceptions**, `verify_sec = 9.42 s`.

### Oracle Performance & Headroom Table (All 42 Continuous SLAs)
Minimum headroom across all 42 cells: **`+15.37%`** (`Asymmetric bridges / E`). All 42 cells pass with `>= 15%` headroom.

| Regime | F (limit / hr) | M (limit / hr) | C (limit / hr) | E (limit / hr) | S (limit / hr) | U (limit / hr) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slow reference motion | 0.0131 / 0.0410 (+68.2%) | 0.0592 / 0.0836 (+29.2%) | 0.0993 / 0.1306 (+23.9%) | 0.0238 / 0.0321 (+25.8%) | 0.0311 / 0.0459 (+32.3%) | 0.0580 / 0.0840 (+31.0%) |
| Low gain | 0.0117 / 0.0302 (+61.3%) | 0.0504 / 0.0703 (+28.3%) | 0.0982 / 0.1202 (+18.3%) | 0.0233 / 0.0279 (+16.6%) | 0.0310 / 0.0438 (+29.1%) | 0.0565 / 0.0749 (+24.6%) |
| Asymmetric bridges | 0.0135 / 0.0317 (+57.4%) | 0.0539 / 0.0769 (+29.9%) | 0.0993 / 0.1200 (+17.3%) | 0.0234 / 0.0276 (+15.4%) | 0.0308 / 0.0435 (+29.2%) | 0.0572 / 0.0727 (+21.3%) |
| Blink and mains surge | 0.0120 / 0.0330 (+63.7%) | 0.0488 / 0.0736 (+33.7%) | 0.1009 / 0.1211 (+16.7%) | 0.0238 / 0.0284 (+16.2%) | 0.0322 / 0.0440 (+26.7%) | 0.0590 / 0.0742 (+20.4%) |
| Intermittent link | 0.0164 / 0.0401 (+59.0%) | 0.0659 / 0.0983 (+32.9%) | 0.1060 / 0.1381 (+23.3%) | 0.0253 / 0.0329 (+23.0%) | 0.0324 / 0.0479 (+32.3%) | 0.0613 / 0.0891 (+31.2%) |
| Broadband pickup | 0.0109 / 0.0297 (+63.3%) | 0.0505 / 0.0701 (+28.0%) | 0.0972 / 0.1195 (+18.7%) | 0.0228 / 0.0275 (+17.1%) | 0.0304 / 0.0432 (+29.7%) | 0.0550 / 0.0726 (+24.2%) |
| **Pooled** | **0.0129 / 0.0339 (+61.9%)** | **0.0548 / 0.0775 (+29.3%)** | **0.1001 / 0.1231 (+18.6%)** | **0.0237 / 0.0292 (+18.7%)** | **0.0313 / 0.0441 (+29.0%)** | **0.0579 / 0.0775 (+25.4%)** |

## 4. Independent Wrong-Control Discrimination Matrix
All control scripts are archived privately under `authoring/bme-211-neurips-s-2-m-former-spiking-symme/b-controls/`. Every wrong control failed decisively with `reward = 0.0`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Metrics (`F, M, C, E, S, U`) |
| --- | --- | ---: | ---: | ---: | --- |
| `01_nop` (Harbor) | Untouched starter workspace (`NotImplementedError`) | `0.0` | `5 / 55` | 9 | N/A (receiver raises `NotImplementedError`) |
| `02_standalone_bypass` | Edits above marker & patches `DualBlock.observe` | `0.0` | `1 / 55` | 10 | Caught immediately by `integrity_and_anti_bypass` |
| `03_decoupled_static` | Legal static median subtraction + ridge + static contact + point paths | `0.0` | `13 / 55` | 7 (all 6 regimes + pooled) | `F=0.4613, M=0.1943, C=0.7754, E=0.6289, S=0.2581, U=1.7214` |
| `04_r1_winner_replay` | Archived Round-1 `gpt-6.2-sol medium` winning solution (`r1_winner`) | `0.0` | `19 / 55` | 7 (all 6 regimes + pooled; 36/42 SLAs) | `F=0.3428, M=0.0682, C=0.3538, E=0.1444, S=0.0874, U=0.5113` |
| `05_strong_competent_no_beta_d` | Independent Round-2 full pipeline (2-path switching, packet offsets/gains, AR(1) motion, contact HMM, AR(2) Kalman + Durbin-Koopman 8 paths) omitting `beta*d*R` coupling | `0.0` | `14 / 55` | 7 (all 6 regimes + pooled; 41/42 SLAs) | `F=0.2814, M=0.0910, C=0.3234, E=0.1416, S=0.0864, U=0.4411` |
| `06_oracle_restore_point_propagate` | Exact oracle `restore`, point-estimate `propagate` (`8× mean`) | `0.0` | `48 / 55` | 5 (`Low gain`, `Asymmetric bridges`, `Blink & mains`, `Broadband`, `Pooled`) | `S=0.0448 > 0.0441` (fails `S` & `U` across 5 families) |
| `07_strong_two_stage_ablation` | Ultra-strong two-stage baseline (freezes two reference templates after pass 0, keeps full joint packet/contact/AR/path machinery) | `0.0` | `39 / 55` | 6 (5 regimes + pooled; 16/42 SLAs) | `C=0.1262 > 0.1231, E=0.0327 > 0.0292, U=0.0839 > 0.0775` (fails `F, C, E, U`) |

*(Sensitivity note: An additional near-oracle check `08_strong_common_beta_ablation` keeping every coupled oracle mechanism intact while replacing per-electrode `beta[c] ~ U(0.6, 1.2)` with its population mean `0.9` passed `55/55` with reduced headroom (`C=+16.4%, E=+15.2%`), confirming that modeling the `d[s]*R` contrast captures the dominant impedance-pickup signal while omitting `beta*d*R` (`05`), omitting two-path template joint refinement (`07`), omitting reference-path switching (`04`), or omitting uncertainty propagation (`06`) all fail decisively.)*

## 5. Verdict
`ready_for_c` — Independent hidden verifier frozen, Harbor `oracle=1.0` (`58.59 s`, `>= 15.37%` headroom on all 42 SLAs) and `nop=0.0` verified with `0` exceptions, and 7 independent wrong controls (including the archived Round-1 winning strategy and multiple strong competent Round-2 baselines/ablations) fail `0.0`. Temporary verification image removed and workspace hygiene confirmed.
