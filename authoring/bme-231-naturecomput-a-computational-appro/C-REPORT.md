# BME-Bench v1.0 — Role C Independent Audit Report (Round 2)

- **Task ID**: `bme-231-naturecomput-a-computational-appro`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline container: `cpus=2`, `memory_mb=4096`, `gpus=0`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2025`, *Nature Computational Science* **5**(5), 405–417 (2025), DOI `10.1038/s43588-025-00796-8`. |
| `paper.pdf` valid on disk | **PASS** | PDF 1.7, 16 pages, 2.0 MiB, SHA-256 `e0ebb2b9542b2311d50c335824d95e04dfcd8e18d5c93ddef2df65d2b57cf54a` (matches `PROVENANCE.md`). |
| `paper.txt >= 14,000 chars` | **PASS** | 65,419 chars / 2,415 lines, SHA-256 `8a4479ac4eeea0b4a6ab26fc6056e34d46292690322570fe2384a9e5f0140651` (matches `PROVENANCE.md`). |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` == `acdaf8c738c51c176aa576615b49b2c1a527ddc0` (matches `seed_spec.json` and `PROVENANCE.md`). |
| `PROVENANCE.md` mechanism map | **PASS** | Maps manuscript §§2.1–2.7, 4.1–4.7, Eqs. 1–10, Table 1, Figs. 2–6 to 10 concrete upstream files (`single_cell_sim.py`, `adex_simulation_network.py`, `Tf_calc/cell_library.py`, `TVB/tvb_model_reference/src/Zerlaut.py`, `parameter_M_Berlin_new.py`, `MF_script_with_OS.py`, `Dyn_Analysis/calculate_b_crit.py`, `functions.py`, `connectivity_68.zip`, `TVB/pci_v2.py`), all verified present on disk. |
| Critical-path upstream integration | **PASS** | `environment/column.py` embeds the exact conductance-moment, quadratic threshold, `erfc` firing-rate transfer routines (`Zerlaut.py:464–548`), `P_e`/`P_i` coefficients (`parameter_M_Berlin_new.py:41–43`), and first-order Euler mean-field step (`advance`). Prefix immutability (`[:2660]`, SHA-256 `ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6`), call counts, and `+0.08 Hz` operator-shift coupling are enforced by the verifier (`standalone_bypass` gets `0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Scanned all 13 files under `tasks/bme-231-naturecomput-a-computational-appro/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper/repo/venue/author identifiers (`sacha`, `tesler`, `cofre`, `destexhe`, `paper_pipeline_hub`, `zerlaut`, `mariasacha`, `researchsquare`, `rs-4610184`, `40437139`, `s43588`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`, `doi.org`, `nature computational`, `tvb`, `thevirtualbrain`, `berlin`).
  - Local/internal infrastructure identifiers (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- Result: **ZERO matches** (`DEEP_GREP_CLEAN`).
- `task.toml` verified: `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource fields (`cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`).
- All 7 solver-facing files match the SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)

- **Authentic Multiscale Computational Systems Biology**: Non-trivial inverse parameter estimation and coupled dynamical forward replay grounded in AdEx conductance-based cortical mean-field dynamics (`column.advance`), coupled to:
  1. A conserved well-mixed finite receptor-modulator bath (`C, H, T` with activity-dependent capture, reversible detachment, irreversible trapping, and `+1.15(H+T)` ms inhibitory decay modulation),
  2. Conserved 3-pool synaptic resource depression/recovery (`X, Y, D` with `-0.12(1-X)E` recurrent excitation loss and delayed `X_s(t) E_s(t)` axonal emission),
  3. Cross-epoch adaptation carryover (`0.82 W_prev + 0.18 w`),
  4. Unregistered 4-site recording bundles (`S_4` port-to-region permutations under nearly-cancelling contrast spatial modes), time-varying non-invertible partner leakage, unknown site sensitivity `g`, linear drift, 5.5%/10x heavy-tailed outlier innovations, and missing sweeps,
  5. Whole-cortex (`N = 68`) delayed tract network replay under sham and repeated focal stimulation.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-compbio-gpu:arm64` and retains the default root user.
  - 100% offline, deterministic, CPU-only (`gpus = 0`), with combined peak RSS `1261.05 MiB` (`< 3072 MiB` / `3 GiB` budget).
  - No lingering temporary Docker images (`bme-231` verify image confirmed removed).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination (PASS)

- **No Shortcut / No Recipe Leak**: `CONTRACT.md` specifies the complete generative/physical equations, coordinate systems, tolerances, probes, and all 25 SLA ceilings without leaking any closed-form inversion algorithm. The problem is non-convex with discrete `S_4` bundle registration, nonlinear global bath coupling, and heavy-tailed contaminated noise — not self-fuzzable or KKT-certifiable.
- **Oracle Integrity**: `solution/solve.sh`, `solution/inverse.py`, and `solution/connect.py` contain zero references to `/tests/`, preserve the exact 2660-byte immutable `column.py` prefix (`ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6`), and execute `column.advance` in both `identify` and `replay`.
- **Fair Headroom**:
  - Minimum accuracy headroom across all 25 `CONTRACT.md` ceilings: **+15.37%** (`Rest / Population: 0.639825 <= 0.756`), with all other 24 ceilings at `+22.3%` to `+35.0%`.
  - Runtime headroom: `600 s / 118.49 s = 5.06x` (`>= 4x`). No flaky host-load microbenchmarks.
- **Verified Wrong-Control Matrix** (all JSON receipts inspected directly in `authoring/.../b-controls/r2/results/`):
  - `nop` (Harbor): **0.0** (`4 / 49`)
  - `archived_r1_winner` (Round 1 winning strategy): **0.0** (`20 / 49`, fails 8/9 families including 25/25 SLAs)
  - `standalone_bypass` (blind independent solver bypassing `column.advance`): **0.0** (`43 / 49`, caught in 3 families across 6 checks; simultaneously proves SLA feasibility with pooled `[0.327, 0.396, 0.333, 0.536, 0.719]`)
  - `decoupled_no_ligand_bath`: **0.0** (`24 / 49`, fails 5 SLA families, 25/25 ceilings)
  - `strong_baseline_no_spatial_shrink`: **0.0** (`29 / 49`, fails 5 SLA families, 20/25 ceilings)
  - `strong_baseline_l2_outliers`: **0.0** (`27 / 49`, fails 5 SLA families, 22/25 ceilings)
  - `strong_baseline_bundle_mean_perm`: **0.0** (`44 / 49`, fails 2 regime families, 5/25 ceilings)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

All task file mtimes (`<= 21:19:21`) strictly predate both Harbor verification runs (`21:21:41` and `21:22:09`).

| Run | Trial ID | `reward.txt` | `exception_info` | `results.json` Checks | Wall Time | Combined Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-231-naturecomput-a-computati__UM98XgW` | **`1.0`** | `null` (job & trial) | **49 / 49** (9/9 families) | **118.489 s** | **1261.05 MiB** |
| **Nop** | `bme-231-naturecomput-a-computati__6Bfyvz6` | **`0.0`** | `null` (job & trial) | **4 / 49** (1/9 families) | **5.520 s** | **800.81 MiB** |

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Operator-Shift Coupling Probe (`tests/worker.py` + `tests/grade.py`)**: `worker.py` imports `column`, wraps `column.advance` (counting `identify` and `replay` calls and adding `shift_hz = +0.08` to `drive`), then imports `network`, enforces read-only `batch` and `theta` via `flags.writeable = False` plus SHA-256 verification, and verifies wrapper integrity and empty stdout. In `grade.py`, `ref_conditioning` and `ref_connected` add `+ shift` to `net_u` identically, enforcing `max|theta_s - theta_0| > 0.005`, `max|out_s - ref_unshifted(theta_s)| > 0.001`, and `2e-7 (1 + |ref|)` reconstruction — exact match to `CONTRACT.md`.
2. **Simultaneous Finite-Bath & 3-Pool Resource Physics (`tests/grade.py:100–226`)**: Verified pre-step RHS evaluation, `tau_i_eff = tau_i0 + 1.15*(H+T)`, `net_u = u - 0.12*(1-X)*E`, `0.82*W_prev + 0.18*w` carryover at epoch transitions and reconnection, exact capture/detach/lock and release/clear/refill constants (`0.009`, `0.016`, `0.009`, `0.0025`, `2.5/12`, `2.5/recovery`), and `1e-12` conservation checks (`X+Y+D=1`, `C+mean(H+T)=cum_dose`, nonnegativity, `T` monotonicity) — exact match to `CONTRACT.md`.
3. **Coordinate Registration, Delayed Axonal Emission & All 25 SLA Ceilings (`tests/grade.py:36–43, 190–225, 270–287, 1085–1128`)**: Verified port-to-region map `s_port = s_anat[..., pi]` and partner `a ^ 1`, bundle-constant `initial`/`drive`/`use`/`recovery`, unit-norm `basis` rows, `dose` row sums `<= 1`, `hist_XE[:, 0, :] = X*E` with `t_idx = np.maximum(0, k - lag)` and post-tick `k` output in anatomical order, exact `asinh` scales (`0.10*spread`, `0.015`, `0.0005` on steps `12..L-1`), and all 25 inclusive ceilings — exact match to `CONTRACT.md`.

---

## Final Verdict

Approved **`ready_for_luna`** with **0 defects** and score **97 / 100**.
