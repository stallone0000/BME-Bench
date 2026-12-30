# Role A Repair Report (Round 3) — `bme-124-iros-cressim-mpm-a-material-point`

## Summary of Fixes

Two Role B Round 3 defects were repaired without altering any public task file (`instruction.md`, `task.toml`, `environment/**`), preserving 100% compatibility with Role B's blind frozen verifier (`tests/fixed.sha256`), Day-1 anonymity, and authentic upstream 3-D MLS-MPM suturing execution:

1. **`ORACLE_CONVERGENCE_STEP_STARVATION` fixed in `solution/identify.cpp`**:
   - **Root cause**: `stepReaction()` previously scaled the global step factor `alpha` by `0.25 / peakP` across all 50 joint variables (12 specimen parameters + 14 wrist misalignment parameters + 24 drift parameters), so a single weakly-conditioned tissue parameter step (`peakP ~ 2.0`) starved wrist `(g, Q, c)` and interface updates to `~0.001` per pass. Simultaneously, `identify()` hard-stopped after `2+2+2+3 = 9` passes even while `rfit.cost` was still decreasing rapidly.
   - **Fix**:
     - Decoupled per-component parameter box clamping (`dx[0..11]` clamped to `[-0.25, 0.25]`, lever-arm `c` clamped to `[-1.2, 1.2]`) from the wrist gain/rotation line-search scaling (`alpha = min(1.0, 0.30 / peakWRot)`), with a fallback Levenberg–Marquardt damped solve only if the component-clamped line search fails.
     - Increased reaction-fit pass budgets (`maxPass = 6` for `scale > 2.0`, `8` for `scale = 1.0`) with periodic 3-state bank re-decoding and convergence-based early stopping (`stepDrop <= 1e-3 * max(1, prevCost)` at coarse scales, `1e-4` at `scale = 1.0`) plus final bank-change polish.
2. **`STALE_PUBLIC_HANDOFF` fixed in `PUBLIC-HANDOFF.md`**:
   - Updated `audit_public.py` for Round 3 and regenerated `PUBLIC-HANDOFF.md` and `private-files.sha256` with verified SHA-256 digests for all 22 public files and zero anonymity/provenance leaks across all task files.

## Authentic Real-BME-Systems & Upstream Integration

- Static C++17 CPU executable built inside `bmebench-base-physics-robotics:arm64` (`-O3 -ffp-contract=off -fno-strict-aliasing`, root preserved for Harbor, no GPU or network required).
- Preserves the upstream 3-D affine MLS-MPM scatter/gather (`core/transfer.h`), finite arc and strand SDF contact queries (`core/sdf.h`), and rigid reaction accumulation (`engine.cpp`, `operators.cpp`), coupled with irreversible distortional Neo-Hookean softening + viscoelastic fading memory (`core/constitutive_models.h`), simultaneous nonlinear stick-slip axial shear yield contact + rigid-body inertia + two-limb irreversible take-up clutch (`core/mpm_rigid_contact.h`), and paired inverse calibration under 6-axis wrist misalignment, camera rotation, wrapped optical velocity phase, 3-state switching bandwidth filtering, shared fractional exposure, integer clock delays, edge-reaching gaps, drift, and load-weighted complementary-phase faults (`identify.cpp`).
- Public one-particle smoke check (`./smoke.sh`) passes cleanly on both starter and solved workspaces (`Interface OK`).

## Docker Verification Receipts (Offline, 2 CPUs, 3 GiB RAM, No Swap, No GPU)

### 1. Frozen Blind Verifier (`tasks/.../tests/test.sh`, 45 Checks)

All runs executed inside isolated offline containers (`--cpus=2 --memory=3g --memory-swap=3g --network none`). Logs and JSON receipts are stored in `r3_repair/`.

| Candidate / Control | Reward | Passed | Wall (s) | Peak Bytes | Tissue (`<=0.00940`) | Interface (`<=0.00481`) | Linear (`<=0.00140`) | Moment (`<=0.00142`) | Marker (`<=0.00437`) | Deformation (`<=0.00642`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`oracle1`** | **1.0** | **45/45** | **121.61** | 1,498,390,528 | 0.00740 (+21.3%) | 0.00407 (+15.3%) | 0.00026 (+81.5%) | 0.00046 (+67.8%) | 0.00315 (+28.0%) | 0.00378 (+41.1%) |
| **`oracle2`** | **1.0** | **45/45** | **107.24** | 1,493,749,760 | 0.00740 (+21.3%) | 0.00407 (+15.3%) | 0.00026 (+81.5%) | 0.00046 (+67.8%) | 0.00315 (+28.0%) | 0.00378 (+41.1%) |
| `nop` | **0.0** | 5/45 | 3.72 | 130,887,680 | N/A | N/A | N/A | N/A | N/A | N/A |
| `standalone_bypass` | **0.0** | 5/45 | 3.81 | 129,835,008 | N/A | N/A | N/A | N/A | N/A | N/A |
| `decoupled_or_static` | **0.0** | 21/45 | 112.59 | 1,328,664,576 | 0.11235 (-1095.3%) | 0.03030 (-529.9%) | 0.00231 (-64.7%) | 0.00438 (-208.6%) | 0.03111 (-612.0%) | 0.03631 (-465.5%) |
| `strong_competent_baseline` | **0.0** | 21/45 | 172.85 | 1,423,937,536 | 0.11451 (-1118.2%) | 0.04792 (-896.3%) | 0.00244 (-74.1%) | 0.00449 (-216.5%) | 0.03036 (-594.7%) | 0.03569 (-455.9%) |
| `r1_winner_adapted` | **0.0** | 21/45 | 99.50 | 1,273,810,944 | 0.42406 (-4411.3%) | 0.37641 (-7725.7%) | 0.03753 (-2580.8%) | 0.05169 (-3540.4%) | 0.22232 (-4987.4%) | 0.26128 (-3969.8%) |

- **Bit-exact determinism**: `oracle1` and `oracle2` produce identical results across all 43 non-timing cases and all 6 pooled metrics (`fit_determinism_spec0` also confirms exact bit match).
- **Resource & timeout headroom**: Worst oracle runtime is `121.61s` (`4.93x` below `600s` verifier timeout; `4.75x` below `575s` subprocess cap). Peak container RAM including static compilation is `1.498 GB` (`< 50%` of `3.0 GiB` limit; `0 VRAM`).
- **Control discrimination**: All 5 wrong controls score `0.0`. `strong_competent_baseline`, `decoupled_or_static`, and `r1_winner_adapted` each fail all 6/6 duration strata, 12/12 hidden specimens, and all 6/6 pooled gates.

### 2. Unseen-Seed Generalization Suites (`r3_dev/{final_full, fresh_full, fresh2}`, 36 Specimens)

Evaluated in Docker (`--cpus=2 --memory=3g --network none`) via `r3_dev/eval.py`:

- **36/36 specimens** achieved **0 bank errors** (`0 / ~1872` frames), `ph_rms <= 0.00002`, and `vs_O <= 0.00129`.
- **Pooled errors and headroom**:

| Suite (12 specimens) | Elapsed (s) | Tissue (`<=0.00940`) | Interface (`<=0.00481`) | Linear (`<=0.00140`) | Moment (`<=0.00142`) | Marker (`<=0.00437`) | Deformation (`<=0.00642`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r3_dev/final_full` | 108.27 | 0.00756 (+19.6%) | 0.00376 (+21.7%) | 0.00112 (+20.0%) | 0.00114 (+19.5%) | 0.00352 (+19.5%) | 0.00516 (+19.6%) |
| `r3_dev/fresh_full` | 98.44 | 0.00758 (+19.3%) | 0.00398 (+17.3%) | 0.00113 (+19.3%) | 0.00114 (+19.7%) | 0.00351 (+19.6%) | 0.00517 (+19.4%) |
| `r3_dev/fresh2` | 104.10 | 0.00740 (+21.2%) | 0.00317 (+34.2%) | 0.00095 (+31.9%) | 0.00098 (+30.9%) | 0.00318 (+27.3%) | 0.00481 (+25.1%) |

All 6 duration gates (`36, 44, 53, 62, 71, 80`) pass on every suite (`final_full`, `fresh_full`, `fresh2`, and the frozen blind suite).

## Docker Hygiene

Temporary dev images `bmebench-a-bme-124-iros-cressim-mpm-a-material-point:dev` and `:r2` were removed after verification via `docker rmi -f`.
