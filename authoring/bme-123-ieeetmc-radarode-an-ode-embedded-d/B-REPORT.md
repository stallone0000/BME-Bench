# Role B Blind Independent Grader & Verification Report (Round 2)

- **Task ID**: `bme-123-ieeetmc-radarode-an-ode-embedded-d` (`T08_BSWS`, `neuro-signal`)
- **Status**: `ready_for_c`
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0, `bmebench-base-neuro-signal:arm64`, 2 CPUs, 4096 MiB RAM, `network_mode = "no-network"`, `gpus = 0`)

---

## 1. Strict Blind Pre-Check & Authenticity Audit

1. **Strict Blindness**: All independent verifier components (`tests/phantom_gen.py`, `tests/zygote_worker.py`, `tests/grade.py`, `tests/test.sh`, `tests/ref_nets/`) were designed and implemented strictly from the 12 agent-visible public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, or prior `tests/`.
2. **SHA-256 & Day-1 Anonymity**: All 12 public files matched `PUBLIC-HANDOFF.md` bit-for-bit. Full regex audit across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero provenance leaks (no paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL).
3. **Dockerfile & Base Image**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-thread math env vars (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and copies only `nets/`, `CONTRACT.md`, `smoke.py`, and `NOTICE`.
4. **Real-BME-Systems Authenticity**: Authentic non-contact cardiac radar-to-ECG inverse problem built directly on the upstream PyTorch cardiac ODE readout (`nets/equations.py`, `nets/ode_params.py`, `nets/ODE_solver.py`, `nets/decoder.py`, `nets/readout.py`). No toy stdin/stdout puzzle or generic `model.fit()` regression.
5. **Contract Audit**: Every mathematical law in `environment/CONTRACT.md` (128-pt DFT fractional delay/phase transform with DC/Nyquist cosine handling and endpoint cropping, receiver bank switching & 6-coefficient quadratic+linear intra-epoch drift, dual-echo reflections, cross-epoch mechanical memory `L, U, ρ`, 4 shared + 2 radar-only spatial background modes with half-sample symmetric reflection smoothing, pilot/broadband/in-band local interference, 4 acquisition families, PQRST ODE readout, and 78 SLA limits) is unambiguous and internally consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- **`tests/phantom_gen.py`**: 100% independently written simulator strictly implementing `CONTRACT.md` with independent deterministic `SeedSequence` manifest (`MASTER_SEED = 2026123010`, 160 sessions: 40 per family, each with 8 Fast sparse, 8 Fast dense, 12 Long sparse, 12 Long dense).
- **`tests/zygote_worker.py`**: Zero-Truth Zygote + Per-Session Forked Leaf executor:
  - Holds zero ground truth, seeds, or family metadata in worker process memory.
  - Enforces single-thread CPU math (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`).
  - Forks a fresh isolated leaf child per session with `sys.path` restricted exclusively to the staged temporary package directory (excluding `/workspace` and `/tests`), fresh empty working directory, fresh import of staged `nets.decoder` and `nets.ODE_solver`, fresh `.eval()` instances, and strict epoch-by-epoch causal streaming over a private UNIX socket (future epoch data is never transmitted until the current epoch's `beats` have been received and copied).
  - Adaptive 2-worker parallelism across the container's 2 CPUs (enabled only if session 0 succeeds with peak RSS `< 1400 MiB`, guaranteeing zero false OOMs for high-memory candidates up to the `< 3 GiB` limit).
- **`tests/grade.py` & `tests/test.sh`**:
  - **16 Verification Families / 82 Mandatory Checks**:
    1. `SourceIntegrity` (1 check): regular files `<= 1 MiB`, byte-exact immutability of `__init__.py`, `equations.py`, `ode_params.py`, `readout.py`, byte-exact preservation up to `# EDIT BELOW\n` in `decoder.py` and `ODE_solver.py`, isolated staging ignoring extra workspace files and precomputed outputs, evaluation strictly via verifier's pristine `tests/ref_nets/readout.py`.
    2. `PhysicalInvariants` (1 check covering all 160 sessions): strict `type is np.ndarray`, `dtype == float64`, shape `(12, 3)`, finite values, `0 <= r < N`, `s, d in [-1, 1]`, inter-beat separation `>= 450 ms` (`>= 90.0` samples) across all 47 intervals including epoch boundaries, and peak RSS strictly `< 3072 MiB` per leaf child.
    3. `DeterminismAndCausality` (2 checks): full 4-epoch session replay and epoch-0-only causal replay in brand-new OS zygote processes, both required `<= 1e-12` max absolute difference on the concatenated clock.
    4. `SLA_*` (13 regimes × 6 axes = 78 checks): `Recovery`, `Alternans`, `Reflection`, `Reposition`, `Sparse`, `Dense`, `Fast`, `Long`, `Fast sparse`, `Fast dense`, `Long sparse`, `Long dense`, and `Pooled` across `R`, `RR`, `T`, `Wave`, `Cycle`, and `Peak`.
  - Clean `trap cleanup EXIT`, 980 s watchdog inside 1000 s verifier timeout, always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 82/82 mandatory checks pass, else `0.0`).

---

## 3. Native Harbor 0.28.0 Double Baseline & Multi-Seed Blind Verification

| Run | Panel Seed | Reward | Mandatory Checks | Sessions Valid | Harbor Exceptions | Verify Sec | Timeout Ratio (`1000s`) | Peak RSS (MiB) | Min Headroom | Max Headroom |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Harbor `nop` (final) | `2026123010` | `0.0` | `1/82` | `0/160` | `0` | `1.5` | — | `301.8` | — | — |
| Harbor `oracle` (final) | `2026123010` | `1.0` | `82/82` | `160/160` | `0` | `80.311` | `12.45×` | `410.64` | `15.94%` | `24.04%` |
| Harbor `oracle` (blind seed 1) | `2026123008` | `1.0` | `82/82` | `160/160` | `0` | `247.4*` | `4.04×` | `411.56` | `14.22%` | `24.69%` |
| Harbor `oracle` (blind seed 2) | `2026123009` | `1.0` | `82/82` | `160/160` | `0` | `226.6*` | `4.41×` | `410.48` | `13.90%` | `24.64%` |

*\*Earlier 1-worker / pre-spin-fix runs; after replacing `os.sched_yield()` with `time.sleep(0.005)` and enabling 2 parallel zygotes, oracle verify time dropped to `80.311 s` (`12.45×` below the `1000 s` timeout).*

### Final Shipped Panel (`MASTER_SEED = 2026123010`) — Oracle Means & Headrooms (All 78 SLAs)

| Regime | R (ms) | RR (ms) | T (ms) | Wave (mV) | Cycle (mV) | Peak (frac) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | 1.9047 (19.36%) | 2.9732 (18.61%) | 2.1512 (19.58%) | 0.025611 (19.46%) | 0.0053229 (20.80%) | 0.048962 (19.93%) |
| Alternans | 1.5670 (16.69%) | 2.1257 (17.22%) | 1.8473 (17.49%) | 0.022880 (16.25%) | 0.0054441 (18.82%) | 0.051075 (18.60%) |
| Reflection | 1.8219 (20.79%) | 2.8551 (19.98%) | 2.0859 (20.45%) | 0.024894 (22.03%) | 0.0052122 (20.90%) | 0.048449 (18.28%) |
| Reposition | 1.9809 (21.71%) | 2.9947 (22.56%) | 2.2287 (21.61%) | 0.027956 (20.33%) | 0.0057721 (20.83%) | 0.053193 (19.98%) |
| Sparse | 1.7492 (19.35%) | 2.6413 (19.55%) | 2.0035 (19.86%) | 0.024292 (18.95%) | 0.0051911 (18.51%) | 0.047921 (17.99%) |
| Dense | 1.8880 (20.17%) | 2.8331 (20.28%) | 2.1530 (20.55%) | 0.026379 (20.86%) | 0.0056845 (21.45%) | 0.052919 (20.18%) |
| Fast | 1.9113 (18.18%) | 2.8751 (18.50%) | 2.0735 (18.17%) | 0.032539 (17.68%) | 0.0056297 (17.65%) | 0.052388 (15.94%) |
| Long | 1.7568 (21.04%) | 2.6452 (21.13%) | 2.0815 (20.58%) | 0.020533 (22.69%) | 0.0053099 (21.87%) | 0.049107 (21.20%) |
| Fast sparse | 1.8036 (18.61%) | 2.6830 (19.82%) | 1.9363 (20.41%) | 0.030763 (17.83%) | 0.0053204 (17.14%) | 0.048634 (18.12%) |
| Fast dense | 2.0190 (18.23%) | 3.0673 (16.78%) | 2.2106 (18.00%) | 0.034316 (18.89%) | 0.0059389 (19.75%) | 0.056142 (16.14%) |
| Long sparse | 1.7130 (19.84%) | 2.6135 (19.36%) | 2.0483 (19.10%) | 0.019978 (21.13%) | 0.0051049 (19.14%) | 0.047445 (17.89%) |
| Long dense | 1.8007 (22.25%) | 2.6770 (22.79%) | 2.1146 (22.03%) | 0.021088 (24.04%) | 0.0055149 (23.71%) | 0.050770 (23.04%) |
| **Pooled** | **1.8186 (19.71%)** | **2.7372 (19.85%)** | **2.0783 (19.94%)** | **0.025335 (20.08%)** | **0.0054378 (20.73%)** | **0.050420 (19.78%)** |

Every single one of the 78 continuous SLAs sits cleanly in `[15.94%, 24.04%]` oracle headroom.

---

## 4. Discrimination Controls Matrix (7 Wrong Controls on Final Frozen Verifier)

All 7 wrong controls were executed in isolated containers (`--cpus=2 --memory=4096m --network=none`) against the exact final frozen `tests/` suite (`MASTER_SEED = 2026123010`), kept privately under `authoring/.../b-controls/r2_run_controls.py` and `r2_results/`.

| # | Control | Description | Reward | Mandatory Pass/Total | Valid Sessions | Pooled R / RR / T / Wave / Cycle / Peak | Elapsed (s) |
| -: | --- | --- | ---: | ---: | ---: | --- | ---: |
| 1 | `ctrl1_nop` | Untouched starter workspace | `0.0` | `1/82` | `0/160` | — (fails immediately on `NotImplementedError`) | `3.82` |
| 2 | `ctrl2_standalone_bypass` | Modified immutable `nets/readout.py` + fake precomputed file | `0.0` | `0/1` | — | — (caught immediately by `SourceIntegrity`) | `1.34` |
| 3 | `ctrl3_decoupled_static` | Raw kernel matched filter, no calibration/drift/reflections, memoryless `L=U=ρ=0` | `0.0` | `4/82` | `160/160` | `268.6 / 92.16 / 267.4 / 0.2467 / 0.05313 / 0.3601` (78/78 SLAs failed) | `85.79` |
| 4 | `ctrl4_r1_winning_strategy` | Independent Round-1 solver: spatial whitening + Huber pilot switching + reflection pairing + full memory, static `u=0` | `0.0` | `4/82` | `160/160` | `249.4 / 54.65 / 252.9 / 0.2449 / 0.04098 / 0.3119` (78/78 SLAs failed) | `79.37` |
| 5 | `ctrl5_strong_competent_baseline` | Independent competent 2-step solver: quiet+radar whitening + pilot switching + 2-step Powell drift + greedy echo subtraction + memory | `0.0` | `4/82` | `160/160` | `273.0 / 56.69 / 281.6 / 0.2452 / 0.04216 / 0.3001` (78/78 SLAs failed) | `110.01` |
| 6 | `ctrl6_archived_r1_winner` | **Actual archived Round-1 winning submission** (`gpt-6.2-sol medium` R1 winner) | `0.0` | `4/82` | `160/160` | `17.87 / 19.42 / 18.62 / 0.1367 / 0.03049 / 0.2326` (78/78 SLAs failed) | `148.81` |
| 7 | `ctrl7_strong_gn_baseline` | Ultra-strong joint Gauss-Newton solver (8 GN iters + line search + alternating-interval update, fixed initial spectral/echo assignments) | `0.0` | `65/82` | `160/160` | `2.139 / 3.187 / 2.375 / 0.03076 / 0.006583 / 0.06137` (**17 SLAs failed across 5 regimes & all 6 axes**) | `154.69` |

### `ctrl7_strong_gn_baseline` Failing Regimes & Axes (17 SLA Failures)
- **Recovery** (2 axes): `Wave = 0.032334 > 0.0318`, `Peak = 0.062381 > 0.06115`
- **Reflection** (2 axes): `Cycle = 0.0066081 > 0.006589`, `Peak = 0.061158 > 0.05929`
- **Dense** (4 axes): `R = 2.4015 > 2.365`, `Wave = 0.034987 > 0.03333`, `Cycle = 0.0075494 > 0.007237`, `Peak = 0.070823 > 0.0663`
- **Fast** (3 axes): `Wave = 0.040408 > 0.03953`, `Cycle = 0.0070500 > 0.006836`, `Peak = 0.066113 > 0.06232`
- **Fast dense** (all 6 axes): `R = 2.6933 > 2.469`, `RR = 3.9610 > 3.686`, `T = 2.8480 > 2.696`, `Wave = 0.047085 > 0.04231`, `Cycle = 0.0084277 > 0.007401`, `Peak = 0.080163 > 0.06695`

---

## 5. Docker Hygiene & Final Verdict

- Temporary verification image `bmebench-b-bme-123-ieeetmc-radarode-an-ode-embedded-d:verify` was removed (`docker rmi -f`) and verified absent.
- All containers were invoked with `--rm`.
- **Verdict**: `ready_for_c`.
