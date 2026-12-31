# Role B Blind Independent Grader & Verification Report (Round 2)

- **Task ID**: `bme-271-journalofneu-spec2volcamu-net-a-sp`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (CPU-only, `2` CPUs, `4096 MiB` RAM)
- **Status**: `ready_for_c`
- **Verifier Files**: `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/tests/test.sh`, `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/tests/grade.py`

---

## 1. Pre-Check Audit (Strictly Blind on Public Artifacts Only)

All public files were audited against `PUBLIC-HANDOFF.md` before reading `solution/` or any private Role A authoring artifacts:

1. **SHA-256 & Manifest Verification**: Every public file (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/instrument.py`, `environment/model.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) matched `PUBLIC-HANDOFF.md` byte-for-byte.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
3. **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` and preserves default `root` user (required by Harbor Codex).
4. **Real-BME-Systems Authenticity**: `environment/instrument.py` embeds genuine upstream multi-scale spectral convolution (`MultiScaleConv`), time-axis self-attention (`TimeSelfAttention`), and four-direction 2D selective state-space scan (`Spatial` / `selective_scan_fn`) modules as fixed calibrated forward operators (`features`, `maps`, `volumes`) integrated on the critical path of `model.Reconstruction`.
5. **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically well-posed across all acquisition physics, latent processes (recorder scale switching & opposing-network vigilance bouts), vascular coupling (`H`, `k`, `q`, `W`, drainage), interface probes, memory/deadline constraints, and scoring metrics.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` & `tests/grade.py`)

Designed and implemented strictly from `CONTRACT.md` using Harbor 0.28.0 main-container execution (no `tests/Dockerfile`):

- **Persistent Split-Worker Isolation**: Spawns two separate persistent Python processes (`restore` worker and `calibrate` worker) via inline code over dedicated `os.pipe()` FDs (with `/tests` excluded from worker `sys.path` and `argv`), single-thread numerical settings (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`), read-only NumPy inputs (`writeable=False`), `30.0s` readiness deadlines, separate `45.0s` header/metadata/output read deadlines, and captured stdout pipes to enforce zero diagnostic output.
- **Direct Cascade Subprocess Probe**: Runs unmodified `model.Reconstruction()` on the `(24, 10)` probe inside a separate subprocess with wrapped call counters verifying `features`, `maps`, and `volumes` are each invoked exactly once within `45.0s` and agree with split persistent-worker execution on all three arrays within `1e-5`.
- **Eight Distinct Verification Families (42 Mandatory Checks)**:
  1. `F1_integrity_ast` (5 checks): Exact `instrument.py` SHA-256, `model.py` enclosing AST match outside `restore`/`calibrate` bodies, post-run file immutability, zero worker stdout, and no runtime monkey-patching of fixed operators or `forward` methods.
  2. `F2_interface_cascade_probe` (5 checks): `(N, M) = (24, 10)` split & cascade output validity (`dtype`, `shape`, finite, `[-2, 2]`, `[-4, 4]`, off-mask zeros), exact single-call operator check, cascade-vs-split agreement (`<= 1e-5`), zero stdout.
  3. `F3_determinism_stateless_probe` (1 check): `(N, M) = (48, 16)` repeated before and after an unrelated `(48, 16)` subject in the same persistent workers (`max_abs_diff <= 1e-7` on both `restore` and `calibrate`).
  4. `F4_regime_0_shift_drain` (6 checks): 27 subjects (`N=144, M=48`), severe cap displacement (`|d| in [0.50, 0.96]`), spectral peak shifts (`|delta| in [0.55, 1.22]`), heavy electrode dropouts (up to 6/epoch) × heavy drainage (`p_r in [0.28, 0.41]`) & strong HRF rebound (`alpha in [0.14, 0.24]`). All 6 histories `H in {3..8}` represented; 9 subjects per `k` sensitivity band (`[0.25,0.34]`, `[0.34,0.43]`, `[0.43,0.52]`).
  5. `F5_regime_1_shift_vigil` (6 checks): 27 subjects, severe cap/spectral shift & dropout × elevated paired calibration corruptions (higher regional map outliers, stronger common tissue offsets) & weaker vigilance shift (`0.130–0.175`, shorter bouts `6–10`).
  6. `F6_regime_2_interf_drain` (6 checks): 27 subjects, multi-emission overlapping coherent interference (2 rank-1 emissions/run with abrupt mid-run variance jumps of `2.1–2.9×`), frequent high-energy transients (`42%` epochs), strong broadband sensor offsets × heavy drainage & HRF rebound.
  7. `F7_regime_3_interf_vigil` (6 checks): 27 subjects, multi-emission coherent interference & transients × elevated paired corruptions & weaker vigilance shift.
  8. `F8_pooled_and_resource_sla` (7 checks): All 5 float64 pooled error bounds across the 4 regimes (108 subjects, exact `<=` with zero tolerance), worker readiness deadlines (`<= 30s`), and combined Linux `VmHWM` of parent + both persistent workers (`<= 2016 MiB`).

---

## 3. Wrong-Control Discrimination Matrix (6 Controls Against Frozen Verifier)

All private control implementations live in `authoring/bme-271-journalofneu-spec2volcamu-net-a-sp/b-controls/r2/` and were evaluated in isolated `--cpus=2 --memory=4g` Docker containers against the exact frozen `tests/test.sh`:

| Control | Description | Pass / Total | Reward | Source (`<=0.214`) | Volume (`<=0.314`) | Structure (`<=0.234`) | Active (`<=0.215`) | Quiet (`<=0.0386`) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter `model.py` (`NotImplementedError`) | 3 / 4 | **0.0** | — | — | — | — | — | 8.7 |
| `ctrl2_standalone_bypass` | Alters `forward` to bypass `features`/`maps`/`volumes` | 1 / 3 | **0.0** | — | — | — | — | — | 0.0 |
| `ctrl3_decoupled_naive` | Nominal ridge + OLS BOLD (no shifts/scale/interf/vigilance/gain/drain) | 17 / 42 | **0.0** | 0.8172 | 0.9229 | 0.5967 | 0.7207 | 0.1479 | 38.1 |
| `ctrl4a_strong_no_vigilance` | Full expert Stage 1 + strong Stage 2 (tissue offset, Huber, load gain `H,k`, neighbor drainage) **without latent vigilance** | 22 / 42 | **0.0** | 0.1694 | 0.6000 | 0.4101 | 0.4473 | 0.0662 | 236.4 |
| `ctrl4b_strong_no_scale_interf` | Strong Stage 1 (cap+spectral shift, offsets, Huber) **without recorder scale & oblique interference** + full Stage 2 (vigilance HMM + gain + drainage) | 17 / 42 | **0.0** | 0.4578 | 0.6101 | 0.4335 | 0.4656 | 0.1014 | 68.3 |
| `ctrl5_r1_winner` | Archived Round-1 `gpt-6.2-sol medium` winning strategy (`sha256=f9c4ac94...`) | 22 / 42 | **0.0** | 0.3457 | 0.6058 | 0.3523 | 0.5082 | 0.0258 | 226.4 |

All 6 wrong controls fail `0.0` decisively:
- `ctrl4a_strong_no_vigilance` passes Stage 1 (`Source = 0.1694`) across all 4 regimes yet fails all 4 BOLD metrics (`Volume`, `Structure`, `Active`, `Quiet`) across all 4 regimes (20 failures).
- `ctrl4b_strong_no_scale_interf` fails all 5 metrics across all 4 regimes (25 failures).
- `ctrl5_r1_winner` (Round-1 winning agent submission) fails `Source`, `Volume`, `Structure`, and `Active` across all 4 regimes (20 failures), confirming Round-2 non-regression against the Round-1 winning strategy.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom

Executed via `harbor run -e docker` with `allow_internet = false`:

- **Harbor `oracle` job**: `synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-oracle`
  - **Reward**: **`1.0`** (`42 / 42` checks passed, `0` Harbor exceptions)
  - **Verifier runtime**: **`35.96 s`** (vs `verifier.timeout_sec = 600.0 s` → **`16.7×` timeout margin**, well above `>= 4×`)
  - **Combined peak memory (`VmHWM`)**: **`1546.32 MiB <= 2016.0 MiB`** (`parent=538.32 MiB`, `restore=517.81 MiB`, `calibrate=490.18 MiB`; **`+23.3%` headroom**)
  - **Cascade / Determinism probes**: `max_abs_diff = 0.00e+00` on cascade-vs-split (`<= 1e-5`) and repeat-around-unrelated-subject (`<= 1e-7`); `counts = {'features': 1, 'maps': 1, 'volumes': 1}`; `stdout = 0 B`.
- **Harbor `nop` job**: `synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-nop`
  - **Reward**: **`0.0`** (`3 / 4` checks passed, `1` failed on `NotImplementedError`, `0` Harbor exceptions)

### Oracle Error & Headroom Table (Float64)

| Scope | Source (`0.214`/`0.219`) | Volume (`0.314`/`0.333`) | Structure (`0.234`/`0.240`) | Active (`0.215`/`0.225`) | Quiet (`0.0386`/`0.040`) |
|---|---:|---:|---:|---:|---:|
| **Pooled (108 subjects)** | **0.1788 (`+16.5%`)** | **0.2447 (`+22.1%`)** | **0.1917 (`+18.1%`)** | **0.1694 (`+21.2%`)** | **0.0303 (`+21.4%`)** |
| `F4_regime_0_shift_drain` | 0.1663 (`+24.0%`) | 0.2176 (`+34.7%`) | 0.1717 (`+28.5%`) | 0.1493 (`+33.7%`) | 0.0282 (`+29.4%`) |
| `F5_regime_1_shift_vigil` | 0.1889 (`+13.7%`) | 0.2589 (`+22.2%`) | 0.1972 (`+17.8%`) | 0.1777 (`+21.0%`) | 0.0311 (`+22.2%`) |
| `F6_regime_2_interf_drain` | 0.1759 (`+19.7%`) | 0.2444 (`+26.6%`) | 0.1926 (`+19.7%`) | 0.1713 (`+23.9%`) | 0.0299 (`+25.3%`) |
| `F7_regime_3_interf_vigil` | 0.1839 (`+16.0%`) | 0.2579 (`+22.6%`) | 0.2053 (`+14.5%`) | 0.1794 (`+20.2%`) | 0.0321 (`+19.8%`) |

All five pooled continuous SLAs sit squarely in the **`16.5%–22.1%`** headroom sweet spot, and every regime clears every limit with zero Docker hygiene leftovers (`bmebench-b-bme-271-journalofneu-spec2volcamu-net-a-sp:verify` removed; zero orphaned containers).
