# Role B Blind Independent Grader & Verification Report (Round 1)

**Task ID**: `bme-215-neurips-csbrain-a-cross-scale-spat`  
**Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)  
**Verdict**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible artifacts (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/recorder.py`, `environment/smoke.py`, and `PUBLIC-HANDOFF.md`) were inspected strictly BEFORE any contact with `solution/` or `A-REPORT.md`:

- **SHA-256 integrity**: All 6 agent-visible files match `PUBLIC-HANDOFF.md` hashes byte-for-byte.
- **Day-1 anonymity & provenance**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Container & runtime hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user (required by Harbor Codex), pins thread env vars, and contains no network dependencies.
- **Real-BME-Systems authenticity**: Confirmed authentic. The task is rooted in the upstream 19-channel cross-scale spatiotemporal EEG transformer encoder (`PatchEmbedding`, `TemEmbedEEGLayer`, `BrainEmbedEEGLayer`, `EncoderLayer` with `RegionAttentionMaskBuilder` and mod-5 inter-window attention, `Recorder`). Candidates must first diagnose and fix four real firmware/indexing bugs (`ORDER` mask permutation, `INV_ORDER` output unpermutation, `TemEmbedEEGLayer` feature/time axis scrambling, and `EncoderLayer._inter_window_attention` artificial padded keys/values in short last groups), and then solve a tightly coupled nonlinear biomedical inverse problem combining unknown per-bank circular buffer shifts (`d ∈ [-2, 2]`), unknown per-lead-patch log gains (`h ∈ [-0.4, 0.4]`), correlated lead-group dropouts, a non-stationary spatiotemporal Gaussian EEG prior under instantaneous 19-channel common average reference (CAR), and a fixed nonlinear neural telemetry encoder corrupted by unknown per-patch affine calibration `(a[p], b[p, f])`, Gaussian noise `sigma`, and sparse unflagged impulses (`<= 5%`, `3..13` feature units).
- **Contract clarity**: `CONTRACT.md` is unambiguous and internally consistent across DFT conventions (`rfft`/`irfft` with `norm='backward'`), storage-fault formulas, hard invariants, anti-bypass requirements, and all 36 quantitative bounds.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor 0.28.0 main-container verifier (no separate `tests/Dockerfile`; copied to `/tests/` after agent exit and executed via `/tests/test.sh`):

- [ref_firmware.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/ref_firmware.py): Self-contained, tamper-proof independent reference copy of the exact seed-1309 calibration (`torch.manual_seed(1309)`, verified bit-for-bit identical to starter `recorder.py` `state_dict`) and exact contract-compliant forward pass (never imports `/workspace/recorder.py` or `/opt/factory.py`).
- [workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/workloads.py): Fresh deterministic in-memory workload generator using 2D 10–20 scalp topography and fixed RNG seeds (offline, zero precomputed `/workspace` outputs trusted).
- [run_verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/run_verifier.py): Fresh single-thread PyTorch worker (`torch.set_num_threads(1)`) enforcing all 9 hidden test families (58 mandatory checks total), anti-bypass module identity & call-count hooks (including an `id(m_called) == expected_id` guard defeating `copy.deepcopy(self)` shadow clones), `state_dict`/frozen/`eval`/thread-limit immutability checks, peak RSS (`<= 3072 MiB`), and clean crash/timeout handling.
- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/test.sh): Sets thread env vars, manages `TMPDIR` with `trap cleanup EXIT`, enforces `1480s` inner timeout inside `1500s` verifier timeout, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.

### Hidden Test Families (9 Families, 58 Mandatory Checks)

1. `calibration_and_structure` (6 checks): Preserved `LABELS`/`ORDER`/`REGIONS`, instance wiring (`sorted_indices`, `brain_regions`, `area_config`), both GELU encoder layers & module hierarchy, exact ordered `state_dict` (keys, shapes, dtypes, bitwise tensor equality vs reference and repeated `calibrated()`), frozen parameters + `eval` mode, single-thread pin.
2. `firmware_conformance` (12 checks): Masked & unmasked output and `<m(x, mask), probe>` gradient checks (`<= 3e-5` rel L2) across `N ∈ {1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15}`, covering zero patches (masked & unmasked), fully masked time points, regional/heavy masks, `mask=None` vs all-False equivalence (`<= 3e-5`), and exact zero gradient (`grad[mask] == 0.0`).
3. `hard_invariants_and_edges` (4 checks): Two hard-only boundary calls at `N=2, K=4` (single survivor on even bank -> empty odd bank, plus single loss patch) and `N=2, K=40` (single loss patch + single survivor on odd bank -> empty even bank); repeat consistency (`<= 1e-5` on both `restored` and `telemetry`) after intervening recordings; peak worker RSS (`<= 3072 MiB`). In addition, every one of the 33 recovery calls enforces anti-bypass hooks (`root >= 1`, `patch_embedding >= 1`, `encoder.layers[0..1] >= 1`, `proj_out >= 1`, `TemEmbedEEGLayer >= 2`, `BrainEmbedEEGLayer >= 2`), `|restored| <= 1.0`, `|mean_c| <= 1e-6`, bank-common shift (`[-2, 2]`) & clamped gain (`[0.65, 1.52]`) waveform preservation (`<= 1e-5`), and independent reference telemetry consistency (`<= 3e-5`).
4. `regime_posterior_alpha` (10 realizations + 1 SLA = 11 checks): `N=8, K=9`, narrowband posterior alpha sources with 5-lead posterior occipito-parietal dropouts (`sigma=0.046`, `floor=0.021`).
5. `regime_bilateral_burst` (5 realizations + 1 SLA = 6 checks): `N=7, K=11`, bilateral fronto-central-temporal transient bursts with 6-lead bilateral dropout, higher backup noise (`sigma=0.062`) and impulse rate (`4.2%`, up to 12.5 feature units).
6. `regime_staggered_spindles` (5 realizations + 1 SLA = 6 checks): `N=9, K=11`, staggered 11–16 Hz sleep spindles + delta background + elevated flat sensor noise (`floor=0.042`) with rotating 5-lead central/frontal/parietal gaps.
7. `regime_migrating_multiband` (5 realizations + 1 SLA = 6 checks): `N=10, K=12`, anterior-to-posterior migrating theta/alpha/beta bursts with migrating 5-lead gaps (`sigma=0.044`, `floor=0.025`).
8. `regime_chain_surge` (5 realizations + 1 SLA = 6 checks): `N=8, K=10`, focal surge along the longitudinal left temporal bipolar chain (`Fp1-F7-T3-T5-O1`) with chain dropout (`sigma=0.044`, `floor=0.025`).
9. `pooled_sla` (1 check): Arithmetic mean of the 5 regime means evaluated against the tighter Pooled bounds on all 6 axes `(W, V, D, S, B, Z)`.

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All control scripts and logs are kept privately under `authoring/bme-215-neurips-csbrain-a-cross-scale-spat/b-controls/r1/` (never inside `tasks/.../`):

| Control | Description | Reward | Checks Passed | Failed Families | Primary Failure Modes | Elapsed | Peak RSS |
|---|---|---:|---:|---:|---|---:|---:|
| `nop` (Harbor native) | Untouched starter workspace | **0.0** | 7 / 33 | 8 / 9 | Firmware (0/12), hard invariants (1/4), all 5 regimes, pooled | 3.34 s | 632.3 MiB |
| `standalone_bypass` | Repaired firmware; `recover()` invokes `copy.deepcopy(self)` shadow clone | **0.0** | 19 / 33 | 7 / 9 | Passes firmware (12/12); caught immediately (`counts=0`) by `id(m_called)` anti-deepcopy hook | 3.13 s | 632.7 MiB |
| `decoupled_prior` | Repaired firmware + marginal RMS gain + exact Gaussian prior (no packet coupling) | **0.0** | 25 / 33 | 7 / 9 | Fails all 5 regimes on `V` & `Z` (`V=0.053–0.149`, `Z=0.045–0.102`) + amplitude bound on Bilateral burst | 3.62 s | 776.4 MiB |
| `r0_winner` | Archived Round-0 winning strategy (`d=0, h=0, a=1, b=0`, robust packet fit) | **0.0** | 19 / 33 | 7 / 9 | Passes firmware (12/12); fails waveform/amplitude hard invariants & all 5 regimes | 25.98 s | 777.0 MiB |
| `strong_competent` | Repaired firmware + spatial/boundary shift search + time-domain marginal NLL `h` + prior + Huber IRLS `(a,b)` + 35-step L-BFGS packet fit | **0.0** | 27 / 33 | 6 / 9 | Passes calibration (6/6), firmware (12/12), hard edges (4/4); fails all 5 regimes (`V=0.027–0.104`, `Z=0.044–0.056`) & pooled | 29.04 s | 781.7 MiB |
| `strong_cosine_decoupled_h` | Ultra-strong baseline: cosine-domain Gaussian marginal + whole-cap nonlinear shift/gain sync + conditioned source model + 45-step primal-dual packet fit, committing to marginal `h` without joint Schur `(h, source, packet)` coupling | **0.0** | 36 / 42 | 6 / 9 | Passes calibration (6/6), firmware (12/12), hard edges (4/4); fails all 5 regimes (`V` exceeds ceiling after 2–4 recordings: `0.0204>0.0175`, `0.0274>0.0255`, `0.0298>0.0222`, `0.0244>0.0180`, `0.0238>0.0198`) & pooled | 83.16 s | 645.9 MiB |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (0 Harbor exceptions on both runs):

- **`nop`**: `reward.txt = 0.0`, `7/33` checks passed, `3.34 s` verifier runtime (`36 s` total job), `632.3 MiB` peak RSS.
- **`oracle`**: `reward.txt = 1.0`, **`58/58` checks passed**, **`233.68 s`** verifier runtime (`4m 12s` total job), **`666.16 MiB`** peak RSS (`<= 3072 MiB`).
- **Timeout safety margin**: `verifier.timeout_sec = 1500.0 s` = **`6.42×`** oracle verify time (`>= 4×` required).

### Oracle Quantitative Metrics & Fair Headroom Table (All 36 Cells >= 18.01%)

Each cell reports `oracle_mean / contract_limit (headroom%)`:

| Scope | W | V | D | S | B | Z |
|---|---|---|---|---|---|---|
| **Pooled** | `0.1923 / 0.3370` (**42.9%**) | `0.0159 / 0.0203` (**21.5%**) | `0.4156 / 0.6410` (**35.2%**) | `0.1070 / 0.1710` (**37.5%**) | `0.1951 / 0.3740` (**47.8%**) | `0.0229 / 0.0296` (**22.8%**) |
| **Posterior alpha (10)** | `0.1104 / 0.2960` (**62.7%**) | `0.0134 / 0.0175` (**23.3%**) | `0.3193 / 0.6000` (**46.8%**) | `0.0571 / 0.1360` (**58.0%**) | `0.1215 / 0.3230` (**62.4%**) | `0.0202 / 0.0249` (**18.9%**) |
| **Bilateral burst (5)** | `0.2753 / 0.4120` (**33.2%**) | `0.0203 / 0.0255` (**20.3%**) | `0.4706 / 0.6700` (**29.8%**) | `0.1702 / 0.2300` (**26.0%**) | `0.2738 / 0.4510` (**39.3%**) | `0.0340 / 0.0460` (**26.1%**) |
| **Staggered spindles (5)** | `0.2350 / 0.3270` (**28.1%**) | `0.0158 / 0.0222` (**29.0%**) | `0.5684 / 0.7580` (**25.0%**) | `0.1192 / 0.1720` (**30.7%**) | `0.2218 / 0.3640` (**39.1%**) | `0.0216 / 0.0291` (**25.7%**) |
| **Migrating multiband (5)** | `0.1532 / 0.3150` (**51.4%**) | `0.0140 / 0.0180` (**22.4%**) | `0.3476 / 0.5820` (**40.3%**) | `0.0789 / 0.1520` (**48.1%**) | `0.1463 / 0.3390` (**56.8%**) | `0.0168 / 0.0234` (**28.2%**) |
| **Chain surge (5)** | `0.1878 / 0.3840` (**51.1%**) | `0.0162 / 0.0198` (**18.0%**) | `0.3723 / 0.6940` (**46.4%**) | `0.1094 / 0.1910` (**42.7%**) | `0.2123 / 0.4450` (**52.3%**) | `0.0217 / 0.0288` (**24.8%**) |

- **Minimum headroom across all 36 cells**: **`18.01%`** (`Chain surge:V`); binding continuous axes (`V` and `Z`) sit cleanly in the **`18.0%–23.3%`** fair headroom sweet spot.
- **Docker cleanup**: Manual verification tag `bmebench-b-bme-215-neurips-csbrain-a-cross-scale-spat:verify` removed; zero orphaned containers remain.
