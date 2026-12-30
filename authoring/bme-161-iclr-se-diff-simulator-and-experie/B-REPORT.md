# Role B Blind Independent Verifier Report — `bme-161-iclr-se-diff-simulator-and-experie` (Round 2)

## 1. Pre-Check & Authenticity Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and our newly authored `tests/**`. Zero paper titles, venues, authors, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found. All 13 SHA-256 digests in `PUBLIC-HANDOFF.md` matched the workspace files identically.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OpenMP defaults, and contains no network dependencies.
- **Real-BME-Systems Authenticity**: Verified authentic biomedical systems task coupling the 12-lead dynamical ECG simulator (`utils/plant.py`), Einthoven/Goldberger inter-lead constraints (`utils/frontal.py`), latent diffusion decoder (`vae/vae_model.py` `MiniDecoderMSE`), and a causal 5-visit longitudinal calibration problem with resting drift (`load`, `sd`), cross-visit 4-mode rate-adaptation carryover (`g`, `tau`, `h`), unrecorded terminal conditioning (`segment 10`), per-beat trigger jitter, limb cable reseat permutations (`S_3`), respiratory chest strip spatial sensitivity (`D`, `F`, `belt`, `bias`), unknown analog low-pass pole (`p`), AR(1) colored noise, abrupt step + burst motion artifacts, and follow-up chest channel outages.
- **Contract Consistency**: `environment/CONTRACT.md` is mathematically unambiguous, self-consistent, and free of hidden traps.

## 2. Independent Hidden Verifier Design (`tasks/bme-161-iclr-se-diff-simulator-and-experie/tests/`)

Constructed completely blind from `CONTRACT.md` and `environment/**` (prior to inspecting `solution/`):
- `tests/test.sh` (`chmod +x`): Isolated main-container runner (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=1`, `trap cleanup EXIT`, crash-safe fallback ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written).
- `tests/workloads.py`: Independent deterministic generator producing 4 standalone training probes, determinism/causality test subjects (`A`, `B`, `A'`), and 4 hidden acquisition regimes × 96 distinct subjects × 5 visits (`384` subjects, `1,920` visits total). All 384 generated subjects passed our full `verify_generated_subject_contract()` audit against every `CONTRACT.md` bound and acquisition law.
- `tests/run_verifier.py`: Evaluates **8 mandatory hidden families** (`53` binary checks total) across 2 spawned single-threaded CPU worker processes:
  1. `integrity_and_antidevice` (10 checks): SHA-256 verification of the 6 immutable files (`engine.py`, `utils/__init__.py`, `utils/plant.py`, `utils/frontal.py`, `vae/__init__.py`, `vae/vae_model.py`), presence of editable modules, anti-monkey-patch reference checks on immutable functions/methods, and bit-exact immutability of decoder weights and diffusion schedule.
  2. `training_probes_and_gradients` (4 checks): 4 diverse physically valid target `eta` probes verifying exact forward pre-hook (1 decoder call, `x0_pred` match to `1e-12`), output dtype/device/shape/finiteness, and all 3 loss scalars plus all 3 full `(4,4,128)` gradients w.r.t. `noise_estim` within `2e-8 + 2e-7 * abs(ref)`.
  3. `causality_determinism_and_contracts` (3 checks): Same-process `A -> B -> A` repeat test checking `atol=1e-12` reproduction of all returned arrays `(c, d, w, A, B, memory)` across all 5 visits; `A` vs `A'` prefix invariance (visits `0..2` identical, `3..4` altered); return-type, memory `<= 5800`, and physical envelope checks.
  4. `regime_cable_reseat` (7 checks): 96 subjects × 5 visits stressing frequent non-identity limb permutations (`96%` across all 5 non-identity permutations of `S_3`) and strong Wilson terminal `bias` coupling; per-visit envelope + decoder hook + training loss/grad checks + all 6 quantitative axis ceilings.
  5. `regime_slow_front_end` (7 checks): 96 subjects × 5 visits stressing slower analog low-pass poles (`p in [0.52, 0.715]`, large `|p - dial|` up to `0.114`) and stronger high-pass distortion (`hp in [0.942, 0.976]`).
  6. `regime_motion_dropout` (7 checks): 96 subjects × 5 visits stressing large respiratory chest excursions (`F in [0.18, 0.318]`), large strip shifts (`|D| in [0.15, 0.385]`), 3-channel chest dropouts (`75%`) + single-sign dropouts (`52%`), elevated step+burst motion artifacts (`30%` trace rate), and higher trigger jitter.
  7. `regime_axis_excursion` (7 checks): 96 subjects × 5 visits stressing large multi-mode conditioning excursions (`|stress|` up to `1.78`, structured step/ramp/pulse/terminal-contrast protocols), wider segment durations (`1.45–8.95 s`), and strong `load` coupling (`1.40x` amplitude, `1.30x` timing).
  8. `pooled_sla_and_resources` (8 checks): Arithmetic mean of the 4 regimes on all 6 axes against `Pooled` ceilings, plus parent+workers peak RSS `<= 3072 MiB` and wall-clock time `<= 1200 s`.

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward = 1.0`, `53/53` checks passed, `0` Harbor exceptions, verifier runtime `99.21 s` (`12.1×` margin under `verifier.timeout_sec = 1200 s`), peak RSS `1779.84 MiB <= 3072 MiB`.
- **Harbor `nop`**: `reward = 0.0`, `15/53` checks passed (`38` failed), `0` Harbor exceptions, verifier runtime `9.46 s`, peak RSS `1729.14 MiB`.
- **Minimum Oracle Headroom across all 30 continuous SLA checks**: **`16.26%`** (all 30 checks satisfy `>= 15%` fair oracle headroom).

| Scope | Voltage (µV) | Slew (mV/s) | Response (µV) | Late (µV) | Outage (µV) | Guidance (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled** (Oracle / Ceil / HR%) | 6.031 / 7.589 (**20.5%**) | 0.250 / 0.3535 (**29.4%**) | 10.445 / 12.843 (**18.7%**) | 5.732 / 7.270 (**21.2%**) | 8.320 / 9.986 (**16.7%**) | 2.038 / 2.620 (**22.2%**) |
| **Cable reseat** | 5.580 / 7.010 (**20.4%**) | 0.243 / 0.3529 (**31.2%**) | 9.560 / 11.882 (**19.5%**) | 5.164 / 6.457 (**20.0%**) | 7.788 / 9.300 (**16.3%**) | 2.005 / 2.669 (**24.9%**) |
| **Slow front end** | 6.005 / 7.526 (**20.2%**) | 0.236 / 0.3444 (**31.6%**) | 10.589 / 12.787 (**17.2%**) | 5.814 / 7.282 (**20.2%**) | 8.214 / 9.842 (**16.5%**) | 1.901 / 2.574 (**26.1%**) |
| **Motion dropout** | 6.692 / 8.651 (**22.7%**) | 0.280 / 0.3897 (**28.3%**) | 11.495 / 14.606 (**21.3%**) | 6.362 / 8.504 (**25.2%**) | 9.222 / 11.317 (**18.5%**) | 2.260 / 2.747 (**17.7%**) |
| **Axis excursion** | 5.846 / 7.544 (**22.5%**) | 0.240 / 0.3445 (**30.2%**) | 10.137 / 12.725 (**20.3%**) | 5.588 / 7.194 (**22.3%**) | 8.055 / 9.975 (**19.3%**) | 1.985 / 2.617 (**24.2%**) |

## 4. Discrimination Control Matrix (5 Independent Wrong Controls)

All private control scripts and outputs are stored under `authoring/bme-161-iclr-se-diff-simulator-and-experie/b-controls/r2/`.

| Control | Description | Reward | Pass / Total | Runtime (s) | Peak RSS (MiB) | Failure Summary |
|---|---|---:|---:|---:|---:|---|
| **Control 1: `nop`** (Harbor) | Untouched starter `calibration.py` + `simulator_trainer.py` | **0.0** | 15 / 53 | 9.46 | 1729.1 | Fails all 4 standalone training probes + all 4 regimes (legacy fixed-trajectory loss, missing spectral term) |
| **Control 2: `ctrl2_bypass`** | Bypasses supplied `decoder(x0_pred)` via synthetic interpolation | **0.0** | 15 / 53 | 5.26 | 1694.9 | Caught immediately by decoder forward pre-hook (`0` calls != `1`) on all standalone & visit probes |
| **Control 3: `ctrl3_decoupled`** | Exact trainer + static per-visit OLS ignoring `h`, limb perm, `D/F`, steps | **0.0** | 20 / 53 | 37.35 | 1731.0 | Passes integrity/training/determinism; fails all 4 regimes & pooled (e.g. Cable reseat V=`140.2 µV`, Outage=`75.4 µV`, envelope violations on follow-up) |
| **Control 4: `ctrl4_strong_competent`** | Exact trainer + full AR(1) whitening + step/burst projection & masking + 6-way limb perm + joint `p/D/F/bias/jitter` GN + 95×95 Kalman `load`/`sd` prior + nominal `g=1, tau=[5,3,12,7]` `h` carryover (no joint subject-level `(g, tau)` covariance inference) | **0.0** | 23 / 53 | 106.20 | 1773.2 | Passes all 23 structural/contract/training checks; **fails ALL 30 quantitative axis checks** across all 4 regimes & pooled (Pooled: V=`13.62`, S=`0.660`, R=`15.34`, L=`12.38`, O=`14.64`, G=`6.46%`) |
| **Control 5: `ctrl5_r1_winner`** | Archived Round-1 winning strategy (`a-controls/r1_winner/utils/`) | **0.0** | 23 / 53 | 201.76 | 1789.4 | Passes all 23 structural/contract/training checks; **fails ALL 30 quantitative axis checks** across all 4 regimes & pooled (Pooled: V=`42.86`, S=`2.063`, R=`39.32`, L=`38.24`, O=`42.74`, G=`20.44%`) |

### Pooled Comparison: Oracle vs Strong Competent Baseline vs Round-1 Winner vs Ceilings

| Axis | Contract Ceiling | Oracle | Strong Competent Baseline (`ctrl4`) | Archived `r1_winner` (`ctrl5`) |
|---|---:|---:|---:|---:|
| Voltage (µV) | 7.589 | **6.031** (+20.5%) | 13.619 (-79.5%) | 42.862 (-464.8%) |
| Slew (mV/s) | 0.3535 | **0.2496** (+29.4%) | 0.6597 (-86.6%) | 2.0633 (-483.7%) |
| Response (µV) | 12.843 | **10.445** (+18.7%) | 15.338 (-19.4%) | 39.316 (-206.1%) |
| Late (µV) | 7.270 | **5.732** (+21.2%) | 12.382 (-70.3%) | 38.236 (-425.9%) |
| Outage (µV) | 9.986 | **8.320** (+16.7%) | 14.641 (-46.6%) | 42.740 (-328.0%) |
| Guidance (%) | 2.620 | **2.038** (+22.2%) | 6.460 (-146.6%) | 20.444 (-680.3%) |

## 5. Verdict

All pre-checks, independent hidden families (8 families, 53 checks), discrimination controls (5/5 failed `0.0`, including a strong classical Kalman+GN baseline and the archived Round-1 winning strategy), and native Harbor 0.28.0 double baselines (`oracle=1.0`, `nop=0.0`, `0` exceptions, `>= 16.26%` oracle headroom on every continuous SLA, `99.21 s` verify time, `1779.84 MiB` peak RSS) passed. Ready for Role C (`ready_for_c`).
