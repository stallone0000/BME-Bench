# Role B Blind Independent Verifier Report — `bme-211-neurips-s-2-m-former-spiking-symme`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blindness**: All hidden tests, regime generators, and wrong controls were designed and validated solely from agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/circuit.py`, `environment/receive.py`, `environment/smoke.py`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or Role A private files.
- **Day-1 Anonymity & SHA-256 Integrity**: Every public file matched `PUBLIC-HANDOFF.md` byte-for-byte. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker Base & User Check**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical inverse-problem + nonlinear spiking-transformer uncertainty propagation task. Candidates implement `DualBlock.restore` and `DualBlock.propagate` inside the frozen four-step spiking temporal-frequency dual-branch instrument (`circuit.py`), jointly inferring 10 latent AR(2) neural/artifact sources, 64-channel 8-state Markov contact/electrolyte-bridge states, and per-packet multi-bank timing offsets, then propagating calibrated posterior trajectory ensembles through `DualBlock.observe`.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), isolated `mktemp -d` with `trap cleanup EXIT`, 2-thread BLAS/PyTorch pinning, safe crash fallback guaranteeing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/ref_circuit.py`: Independent immutable copy of the frozen `DualBlock` instrument so scoring never relies on the candidate's `/workspace/circuit.py` instance.
- `tests/workloads.py`: Deterministic, fixed-seed generator (offline CPU) synthesizing 12 wearable auditory EEG acquisition regimes × 2 independent recordings (24 scored recordings, `N in [1024, 1408]` divisible by 128) plus 3 boundary/contract/determinism probes (`N = 128` zero-loss, `N = 256` max-loss `0.15`, `N = 256` repeated determinism probe).
- `tests/verify.py`: Runs all **50 mandatory hidden checks** across **8 verification families**:
  - **F1 (`F1_nominal_attention`)**: `R01_nominal_balanced`, `R02_lateral_attention` (lateral alpha/theta attention switches).
  - **F2 (`F2_electrolyte_bridging`)**: `R03_heavy_bridging` (`pi_0=0.34`), `R04_asym_bank_bridges` (asymmetric bank bridging + correlated montage).
  - **F3 (`F3_fast_contact_switching`)**: `R05_fast_contact_chatter` (`h=0.052`), `R06_rapid_intermittent` (`h=0.042`, elevated attenuation `pi_1=0.11`), exercising `M_cap = 0.0615 * (h/0.02)^0.25`.
  - **F4 (`F4_ocular_line_artifacts`)**: `R07_blink_storm` (6 episodic ocular bursts), `R08_line_ocular_surge` (ocular + 50 Hz mains surge).
  - **F5 (`F5_dropout_low_snr`)**: `R09_high_packet_loss` (`p_loss=0.14`, `N=1280`), `R10_low_snr_attenuated` (elevated noise + dry contact attenuation).
  - **F6 (`F6_broadband_montage`)**: `R11_broadband_fast_gamma` (strong 23/38.5 Hz beta/gamma sensitive to $\pm 2$-sample packet skew), `R12_correlated_montage` (`N=1408`, correlated scalp projection).
  - **F7 (`F7_integrity_antibypass`)**: Exact SHA-256 byte-for-byte verification of `/workspace/receive.py` and the frozen prefix of `/workspace/circuit.py` up to `# Editable receiver starts here`, plus independent `RefDualBlock.observe` scoring.
  - **F8 (`F8_contract_boundary_resource`)**: Boundary lengths (`N=128`, `N=256`), `p_loss in {0.0, 0.15}`, input `record` & `mean` immutability, float64 dtype/shape/bounds (`[-32, 32]`, `[0, 1]`), centering `<= 1e-8`, 4096-byte `.npy` overhead budget, order-invariant determinism (`<= 1e-10`), 480 s receiver timeout, and `<= 3072 MiB` peak RSS budget.
  - **F0 (`F0_pooled_sla`)**: All 6 pooled contract ceilings (`F, M, C, E, S, U`) evaluated with exact unrounded inclusive checks.

## 3. Discrimination Control Matrix (Private `b-controls/`)

| Control | Reward | Cases Passed | Pooled F (`<=0.0495`) | Pooled M (`<=0.036`) | Pooled C (`<=0.01835`) | Pooled E (`<=0.000808`) | Pooled S (`<=0.041`) | Pooled U (`<=0.077`) | Failure Mode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `00_blind_reference_pass` (Role B independent solver) | **1.0** | 50/50 | 0.033895 | 0.021681 | 0.015129 | 0.000711 | 0.032471 | 0.057278 | Passes 100% blindly from `CONTRACT.md` |
| `01_nop` (untouched starter) | **0.0** | 3/50 | — | — | — | — | — | — | `NotImplementedError` in `restore`/`propagate` |
| `02_standalone_bypass` | **0.0** | 30/50 | 0.250000 | 0.250000 | 1.067375 | 0.891533 | 0.275342 | 3.059122 | Fails `F7` SHA-256 integrity + all 6 pooled & 12 regimes |
| `03_decoupled_static` | **0.0** | 32/50 | 0.444082 | 0.154144 | 0.435963 | 0.095016 | 0.171101 | 0.708692 | Fails all 6 pooled metrics & all 12 regimes |
| `04_strong_competent_baseline` (exact HMM + intact-only banded AR(2) smoother + Huber packet align + diagonal jitter) | **0.0** | 33/50 | 0.044192 | **0.066142** | **0.038555** | **0.003034** | **0.043792** | **0.114942** | Fails 5/6 pooled axes (`M, C, E, S, U`) & 12/12 regimes across all 6 families |
| `05_exact_restore_point_propagate` (near-Bayes `restore`, point-estimate `propagate`) | **0.0** | 45/50 | 0.033895 | 0.021681 | 0.015129 | 0.000773 | **0.046358** | 0.073205 | Fails pooled `S` (`-13.1%`) & 4 individual regimes |

All 5 wrong controls score `0.0` (5/5 failed).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `50/50` hidden cases passed, `0` Harbor exceptions, verifier runtime `12.10 s` (`receive.py` elapsed `6.68 s`, peak RSS `695.3 MiB <= 3072 MiB`). `verifier.timeout_sec = 600.0 s` (`49.6×` oracle verify time, well above `>= 4×`).
- **Harbor `nop`**: `reward.txt = 0.0`, `3/50` hidden cases passed (`47` failed), `0` Harbor exceptions, verifier runtime `4.52 s`.

### Oracle Headroom Table (Pooled & Worst Individual Regime)

| Metric | Pooled Oracle | Pooled Cap | Pooled Headroom | Worst Individual Regime | Worst Ind. Value | Ind. Cap | Worst Ind. Headroom |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `F` | 0.026243 | 0.0495 | **+47.0%** | `R05_fast_contact_chatter` | 0.047721 | 0.080500 | **+40.7%** |
| `M` | 0.026313 | 0.0360 | **+26.9%** | `R05_fast_contact_chatter` | 0.042625 | 0.078094 | **+45.4%** |
| `C` | 0.014424 | 0.01835 | **+21.4%** | `R06_rapid_intermittent` | 0.015638 | 0.025600 | **+38.9%** |
| `E` | 0.000642 | 0.000808 | **+20.5%** | `R02_lateral_attention` | 0.000726 | 0.001090 | **+33.4%** |
| `S` | 0.032201 | 0.0410 | **+21.5%** | `R08_line_ocular_surge` | 0.033305 | 0.047000 | **+29.1%** |
| `U` | 0.055139 | 0.0770 | **+28.4%** | `R08_line_ocular_surge` | 0.059689 | 0.094000 | **+36.5%** |

Every continuous SLA satisfies `>= 15%` fair oracle headroom (`+20.5%` to `+47.0%` pooled, `+29.1%` to `+45.4%` worst individual), with the binding continuous axes (`C`, `E`, `S`) centered in the `15%–24%` sweet spot.

## 5. Verdict
`ready_for_c` — Independent verifier frozen, 5/5 wrong controls fail `0.0`, native Harbor `oracle=1.0` / `nop=0.0` with `0` exceptions, zero temporary Docker artifacts left behind.
