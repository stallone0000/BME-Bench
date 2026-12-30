# Provenance — `bme-151-naturecommun-a-physics-informed-ei`

- **Paper Title**: A Physics-Informed Eikonal Model for Simulating Arrhythmias in the Human Heart in Real-Time
- **Authors**: Thomas G. Schrotter, Matthias A. F. Gsell, Elena Zappon, Christoph M. Augustin, Aurel Neic, Simone Pezzuto, Gernot Plank
- **Venue**: Nature Communications (2026) — preprint posted October 17, 2025 (Research Square `rs-7741556/v1`), published July 29, 2026
- **DOI**: `10.1038/s41467-026-76050-0`
- **Paper URL**: `https://www.researchsquare.com/article/rs-7741556/latest.pdf`
- **Official Upstream Repository**: `https://github.com/medunigraz/pie-model-experiments`
- **Pinned Commit SHA**: `272fa325c76626b0bf453976527cc895be51a3e0`
- **Subdomain / Stack**: `T06_CPS` / `physics-robotics` (CPU-only)

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equations / Algorithm | Upstream Repo Presence & Exact Evidence |
|---|---|
| **Methods — Encoding Cellular States (FSM)** (pp. 18–21, Eqs. (1)–(5)) | **MISSING (Closed-Source Proprietary)**: Not in repo. Executed by closed binary `./bin/pie-solver` referenced in `eval.sh` and `scripts/performance_eval.py`. |
| **Methods — Reentrant Wave Propagation Model (Anisotropic Eikonal + Curvature + CV Restitution)** (pp. 22–24, Eqs. (6)–(11)) & **Appendix B.1 Depolarization Phase (FIM + Fixed-Point Curvature/DI Loop)** (pp. 47–50, Eqs. (B19)–(B26)) | **MISSING (Closed-Source Proprietary)**: Not in repo. Paper *Code Availability* (p. 31) and `README.md` explicitly state: *"The implementation of the solver requires proprietary libraries which cannot be publicly disclosed"* and *"the PIE-Solver executable version 1.0 ... cannot be publicly disclosed because it relies on proprietary libraries."* |
| **Methods — Voltage Recovery & Local Electrotonic Diffusion** (pp. 24–27, Eqs. (12)–(19)) & **Appendix B.2 Repolarization Phase** (pp. 51–52, Eqs. (B27)–(B30)) | **MISSING (Closed-Source Proprietary)**: Not in repo (inside closed `./bin/pie-solver`). |
| **Appendix A.5 — Lead-Field ECG Recovery** (pp. 45–46, Eq. (A18)) | **MISSING (Closed-Source Proprietary)**: Calls missing proprietary binaries `./bin/gizmo` (`scripts/performance_eval.py`) and `gizmo_gfsolve` (`scripts/generate_lf.py`). |
| **Methods — Model Calibration (ForCEPSS / TNNP 250µm RD)** (pp. 27–29, Appendix A.1–A.4, Tables A1–A2) | **Static calibration tables & config only**: `calibration/{AP,APDr,CVr}_{healthy,bz}-250um_*.dat`, `calibration/*.sv`, `calibration/variability/{A,B}/*`, `calibration/forcepss/template.plan.json`. Calibration execution requires external `openCARP` + closed `./bin/pie-solver --tune`. Visualization wrapper: `scripts/visualize_calibration.py` (requires `carputils`). |
| **Validation Benchmarks A–F & Mesh Generation** (pp. 8–14, Appendix C.1–C.3) | **Config JSONs + 1 slab mesh + binary wrappers only**: `setups/{A_restitution,B_curvature,C_diffusion,D_anatomical,E_functional,F_wholeheart}/*.plan.json`, `setups/D_anatomical/mesh_1000um/mesh_1000um.{bpts,belem,blon}`. Whole-heart meshes & lead fields (`F_wholeheart`) are embargoed on Zenodo (`10.5281/zenodo.17198150`). `scripts/meshgen.py`, `scripts/performance_scaling.py`, `eval.sh` invoke external `mesher`, `meshtool`, `openCARP`, `mpirun`, and missing `./bin/pie-solver`. |
| **Methods — Error Metrics & Post-Processing** (pp. 29–30, Table 1, Figs. C3–C4) | **Post-processing / plotting scripts + precomputed ECG JSONs**: `results/ecg/*.json` (precomputed whole-heart ECGs), `scripts/{ecg_quantitative.py,ecg_comparison.py,ecg_comparison_v2.py,error_density.py,frequency_maps.py,phase_singularity_error.py,phasefield_correlation.py,plot_outliers.py,track_phase_singularity.py,apply_tstart_offset.py,dat2bdat.py}` (most depend on missing `carputils.carpio.igb` or `neurokit2`). |

## Stage 0 Strong-Fit Gate Verdict

**BLOCKED (`SKIP_NON_FIT`)**: The official repository `medunigraz/pie-model-experiments` does **not** contain any source code or binary for the core Physics-Informed Eikonal (`pie-solver`) or lead-field (`gizmo`) engines — both are explicitly withheld as closed-source proprietary executables built on non-public libraries (and only referenced via a non-public `pie-image.sha256` tarball). All 16 `.py` files in `scripts/` are plotting/post-processing scripts (depending on `carputils`/`neurokit2`) or subprocess wrappers invoking missing proprietary/external binaries (`./bin/pie-solver`, `./bin/gizmo`, `gizmo_gfsolve`, `openCARP`, `mesher`, `meshtool`). Whole-heart meshes and lead-field data are likewise absent (embargoed on Zenodo `10.5281/zenodo.17198150`). Per Stage 0 Strong-Fit Gate, this task is skipped immediately without force-fitting.
