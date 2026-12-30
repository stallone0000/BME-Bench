# Role B Blind Independent Verification Report — `bme-142-naturebiomed-towards-a-general-pur`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict blind independence**: Designed, calibrated, implemented, and froze `tests/test.sh` and `tests/verify.py` solely from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without inspecting `solution/` or Role A private files.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All SHA-256 checksums match `PUBLIC-HANDOFF.md` verbatim. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, method names, local usernames, hostnames, internal paths, or mirror URLs found. `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and retains default `root` user.
- **Real-BME-Systems Authenticity**: Verified authentic coupled multi-echo 4D fMRI inverse problem executing through the upstream 4D patchify/unpatch and shifted-window `WindowBlock` (`windows.py`, `volume.py`, `run.py`), combining redundancy-weighted patch masking (`WindowBlock.survival`), coupled motion (`delta`) and slice-timing (`timing`) trilinear/linear sampling operator `S`, mode-specific spatial maps (`maps`, `split`), temporal design + Gaussian-process residual priors (`design`, `amp`, `tau`), echo-specific scanner-fixed receiver drift (`coil`, `drift`), and unflagged isolated spikes plus full-echo-frame transient readout failures.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint, creates `/logs/verifier`, uses isolated temp workdir with `trap cleanup EXIT`, enforces single-thread deterministic CPU env vars, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory hidden checks pass, else `0.0`).
- `tests/verify.py`: Generates fresh hidden workloads deterministically (`BASE_SEED = 7142000`, 480 clips = 12 acquisition regimes × 40 clips from two equally sized anatomical/physiological cohorts, plus 4 strict boundary/edge-geometry clips and 3 runtime probe clips), invokes the unmodified `/workspace/run.py` CLI subprocess, checks peak RSS (`<= 3072 MiB`), and evaluates **33 mandatory cases across 7 distinct hidden families**:
  1. `integrity_and_antibypass` (9 checks): exact SHA-256 verification of `windows.py` and `run.py`, exact fixed prefix up through `    def forward_decoder(self, y, packet):`, rejection of unmodified starter `volume.py`, AST anti-override check on `Volume`, runtime call-count verification through `WindowBlock.restore` / `Volume.unpatch` / `Volume.forward_decoder`, `torch.float64` CPU tensor contract, input immutability, and order-reversed determinism / clip-independence (`max_diff <= 1e-12`).
  2. `boundary_and_edge_geometry` (4 checks): minimum `(4,4,4,8)` with `K=2, M=1, J=P=Q=1`; odd patch grids `(6,10,6,14)` with non-zero cyclic shifts and `NaN` padding; maximum `(12,12,12,48)` with `K=16, M=8, J=P=Q=6`; extreme `|delta|=2.0` face-clamping, `timing=0.98`, 3-frame consecutive gaps, full-slice dropout, 40σ spikes, and zeroed echo-frame failure — all checking finite `float64` outputs and `<= 1e-7` spatial map-span projection residual.
  3. `physics_invariants_and_resources` (3 checks): all 480 outputs present/finite/exact shape, spatial map-span projection error `<= 1e-7` on every single clip (both `B` onto `maps[:M]` and `N` onto `maps[M:]`), and peak RSS `< 3 GiB`.
  4. `motion_timing_and_drift_regimes` (4 regimes × 40 clips): `R01_nominal_balanced`, `R02_high_motion`, `R03_strong_slice_timing`, `R04_heavy_coil_drift`.
  5. `masking_geometry_and_echo_regimes` (4 regimes × 40 clips): `R05_tight_echo_spacing`, `R06_complete_frame_gaps`, `R07_spatial_hole_gaps`, `R11_asymmetric_padding`.
  6. `adversarial_corruption_and_extreme_regimes` (4 regimes × 40 clips): `R08_severe_spikes`, `R09_echo_frame_attenuation`, `R10_echo_frame_ghosts`, `R12_coupled_extreme`.
  7. `pooled_suite_slas` (5 checks): pooled unrounded arithmetic means across all 12 regimes for `BOLD <= 0.152`, `Amplitude <= 0.190`, `Temporal <= 0.127`, `Connectivity <= 0.074`, `Echo <= 0.177`.

## 3. Independent Wrong-Control Discrimination Matrix
All 5 independent controls (stored privately in `authoring/.../b-controls/`) were executed inside Docker (`--cpus=2 --memory=4g`) against the frozen verifier:

| Control | Description | Reward | Pass / Total | Pooled (BOLD / Amp / Temp / Conn / Echo) | Failed Families / Reason |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `4 / 5` | — | `integrity_and_antibypass` (`volume_py_modified`) |
| `ctrl2_standalone_bypass` | Compilable bypass overriding `Volume.forward` | `0.0` | `4 / 5` | — | `integrity_and_antibypass` (`volume_ast_no_override`) |
| `ctrl3_decoupled_static_nodrift` | Mode-space Cauchy IRLS ignoring motion, timing, and drift | `0.0` | `16 / 33` | `1.604 / 2.003 / 0.594 / 0.412 / 1.839` | All 4 SLA families (12/12 regimes, 5/5 pooled) |
| `ctrl4_gaussian_map_no_robust` | Exact `S` + exact prior + exact drift, L2 Gaussian MAP | `0.0` | `16 / 33` | `0.399 / 0.462 / 0.333 / 0.153 / 0.434` | All 4 SLA families (12/12 regimes, 5/5 pooled) |
| `ctrl5_strong_competent_cauchy_irls` | Exact `S` + exact GP/design prior + exact echo-specific drift + 12-iter voxelwise Cauchy IRLS (`c=2.385`), without echo-frame group failure modeling | `0.0` | `29 / 33` | `0.1575 / 0.1757 / 0.1303 / 0.0670 / 0.1638` | `pooled_suite_slas` (`BOLD`, `Temporal`) & `adversarial_corruption_and_extreme_regimes` (`R09_echo_frame_attenuation`, `R12_coupled_extreme`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, **33 / 33** checks passed across all 7 families.
  - Verifier runtime: **`31.01 s`** (gen `5.64 s`, edge `4.31 s`, 480-clip suite `16.96 s`, scoring `4.10 s`) vs `verifier.timeout_sec = 600.0 s` (**19.4×** timeout margin).
  - Peak RSS: **`1050.09 MiB`** (`< 3072 MiB` budget).
  - Max spatial map-span residual across 480 clips: **`8.26e-14`** (`<= 1e-7`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions (`4 / 5`, rejected immediately by unchanged `volume.py` check in `0.001 s`).

### Oracle vs Strong-Competent-Baseline vs Contract Ceilings

| Scope / Metric | Harbor Oracle | Strong Baseline (`cauchy`) | Contract Ceiling | Oracle Headroom |
|---|---:|---:|---:|---:|
| **Pooled BOLD** | `0.11940` | `0.15750` (FAIL) | `0.152` | **+21.4%** |
| **Pooled Amplitude** | `0.13108` | `0.17566` | `0.190` | **+31.0%** |
| **Pooled Temporal** | `0.09918` | `0.13034` (FAIL) | `0.127` | **+21.9%** |
| **Pooled Connectivity** | `0.05115` | `0.06697` | `0.074` | **+30.9%** |
| **Pooled Echo** | `0.12261` | `0.16381` | `0.177` | **+30.7%** |
| **Worst-Regime BOLD** | `0.13430` | `0.19163` (FAIL) | `0.178` | **+24.5%** |
| **Worst-Regime Amplitude** | `0.14980` | `0.22162` | `0.229` | **+34.6%** |
| **Worst-Regime Temporal** | `0.11043` | `0.15071` (FAIL) | `0.146` | **+24.4%** |
| **Worst-Regime Connectivity** | `0.06679` | `0.08611` | `0.087` | **+23.2%** |
| **Worst-Regime Echo** | `0.13990` | `0.19935` | `0.206` | **+32.1%** |

## 5. Verdict
`ready_for_c` — All blind independence, anonymity, authenticity, wrong-control discrimination (`5/5` failed), native Harbor `oracle=1.0` / `nop=0.0`, headroom (`21.4%–34.6%`), runtime (`19.4×` margin), and Docker hygiene requirements are fully satisfied.
