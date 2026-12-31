# BME-Bench v1.0 — Role B Blind Independent Verification Report (`bme-237-ismb-fast-and-scalable-wasserstein`, Round 2)

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and first ran the complete hidden verifier (`tests/assay_gen.py`, `tests/verify.py`, `tests/test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/`. On the very first blind Harbor run against `oracle`, Role A's `solution/fit.py` passed `39/39` checks (`reward = 1.0`). After observing slightly tight headroom (`+7.89%–14.60%`) on a few crowded-well/sparse-reference/flux axes in the initial blind guess, regime mixture/variance parameters were tuned within `CONTRACT.md`'s published bounds to put all 30 continuous SLAs cleanly above the `>= 15%` fair oracle headroom target (`+19.78%` minimum headroom), followed by a bit-identical autograd speedup and final Harbor double baseline.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 12 SHA-256 hashes in `PUBLIC-HANDOFF.md` match byte-for-byte; recursive regex audit across `instruction.md`, `task.toml`, and `environment/**` (excluding generic GPL-3.0 `LICENSE`) found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Dockerfile & Environment**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user (Harbor Codex compatible), and caps BLAS/OpenMP/PyTorch threads to 2 (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Verified genuine upstream neural optimal transport architecture (`LBNN` with `CayleyLayer` orthogonal parameterizations and `GroupSort` activations in `panel/layers.py`, `panel/models.py`, `panel/geometry.py`) embedded in a deeply coupled causal single-cell pulse–wash–rechallenge imaging deconvolution and mechanistic kinetic inverse problem. No regression to a toy puzzle or generic ML wrapper.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-237-ismb-fast-and-scalable-wasserstein/tests/`)

Files staged into `/tests/` by Harbor 0.28.0:
- `tests/test.sh`: Crash-safe executable entry point (`trap cleanup EXIT`, `chmod 700 /tests` privilege isolation, `mkdir -p /logs/verifier`, thread throttling, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` output).
- `tests/ref_env/`: Exact SHA-256 verified copies of the 5 immutable environment files (`panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py`, `run.py`).
- `tests/assay_gen.py`: Deterministic hidden synthetic plate generator (`G=112`, `N=40`, `48` features, `9` dose tracks, `5` intervals) enforcing exact `LBNN` linearity $-\phi(x + s v) = q + s$ on $[0, 3]$ (`< 1e-11`), strictly nonnegative markers on $[0, 3]$, tie-free untreated scores (~3-unit span), cell-dependent `GroupSort` regions/directions, smooth DCT-II kinetic profiles over fractional rank (up to 3 cycles/unit rank with decaying amplitudes) strictly preserving rank order at reads and endpoints, switching AR(1)/reset instrument states $(o_0, o_1, b_1, b_2, b_3)$, early sampling (`fraction` in `[0.76, 1.00]`), pooled 3-well mixtures (`mix`), carryover residue (`carry`), pairwise post-binning barcode bleed (`bleed` in `[0.04, 0.28]`), and independent multinomial histograms.
- `tests/verify.py`: Isolated unprivileged (`nobody`) verification harness covering **8 mandatory hidden families (39 total cases)**:

| # | Family | Cases | What It Enforces |
|---:|---|---:|---|
| 1 | `staging_and_construction_probe` | 2 | SHA-256 integrity of immutable workspace files; clean isolated staging of `/workspace/panel/ot.py` only; 60 s unprivileged probe verifying inherited `Geometry.__init__`/`field`/`transport`, `isinstance(model.phi, LBNN)`, exact `source`, and `<= 1e-12` agreement on `score`, `direction`, and `transport(steps)`. |
| 2 | `equivariance_and_isolation_probe` | 2 | Two 120 s unprivileged streaming runs on two extra tie-free plates `A` and `B` (epochs 0–1): Run 1 (`B` then `A` with reversed cell axis) vs Run 2 (`A` then `B`). Verifies determinism, zero cross-plate leakage, and exact cell-relabeling equivariance (`<= 1e-8`). |
| 3 | `physical_invariants_and_interface` | 5 | Strict synchronous zero-lookahead streaming over 20 interleaved plates (100 requests) in one unprivileged `run.py` process: float64 `(112, 9, 40)` finiteness & EOF hygiene; substrate bounds `0 <= s <= 3` and nonnegative reconstructed markers `y >= 0` (`<= 1e-8`); dose & time monotonicity (`<= 1e-8`); rank-order preservation of `-phi(y)` including direct `LBNN` evaluation (`<= 1e-8`); 600 s wall budget and 3072 MiB peak RSS (`VmHWM`). |
| 4 | `regime_capture_shift` | 6 | 5 plates (2800 gate-intervals) with ~1.7x capture-efficiency scales (`b1, b2, b3`), evaluated on Miss, Work, Local, Dose, Flux, Excess (`<=` unrounded float64 `CONTRACT.md` ceilings). |
| 5 | `regime_optical_jump` | 6 | 5 plates (2800 gate-intervals) with ~1.8x detector offset scales (`o0, o1`) and frequent resets (`p_reset=0.80`). |
| 6 | `regime_crowded_wells` | 6 | 5 plates (2800 gate-intervals) with heavier well dose overlap and ~2x acquisition residue (`carry` in `0.25–0.32`). |
| 7 | `regime_sparse_reference` | 6 | 5 plates (2800 gate-intervals) with broader detector blur (`sigma` in `0.19–0.24`) and sparse untreated reference (`130–270` events). |
| 8 | `pooled_multi_regime_sla` | 6 | Pooled RMS across the four regime means on all 6 metrics against tighter `CONTRACT.md` Pool ceilings. |

---

## 3. Adversarial Wrong-Control Discrimination Matrix

All controls were stored privately under `authoring/bme-237-ismb-fast-and-scalable-wasserstein/b-controls/` and executed under `--cpus=2` with BLAS/OMP/Torch thread caps = 2:

| Candidate / Control | Reward | Passed / Total | Failed Families | Pooled Miss / Work / Local / Dose / Flux / Excess | Failure Diagnosis |
|---|---:|---:|---:|---|---|
| **Oracle (`solution/fit.py`)** | **1.0** | **39 / 39** | 0 / 8 | `0.011926 / 0.014339 / 0.003030 / 0.007227 / 0.018404 / 0.012343` | Passes all 39 checks with `+19.78%` to `+34.44%` headroom. |
| **Control 1: `nop` (starter)** | **0.0** | 14 / 39 | 5 / 8 | `1.118894 / 1.111804 / 0.014548 / 0.202628 / 0.353970 / 0.000000` | Fails all 25 non-excess SLA checks across all 4 regimes & pool. |
| **Control 2: `standalone_bypass`** | **0.0** | 13 / 39 | 6 / 8 | `1.118894 / 1.111804 / 0.014548 / 0.202628 / 0.353970 / 0.000000` | Caught by `construction_and_geometry_probe` (overrides `Geometry.__init__`/`transport`, `phi=None`) plus 25 SLA failures. |
| **Control 3: `decoupled_static_naive`** | **0.0** | 9 / 39 | 5 / 8 | `0.124542 / 0.091617 / 0.014548 / 0.036245 / 0.074546 / 0.065269` | Passes interface/invariants, fails **30/30** SLA checks (homogeneous gate model ignoring bleed, carry, capture bias, detector 1, rank profiles). |
| **Control 4: `strong_competent_baseline`** | **0.0** | 9 / 39 | 5 / 8 | `0.024332 / 0.026513 / 0.005927 / 0.011711 / 0.037936 / 0.025261` | Full ODE + analytical sensitivities + exact 2x2 bleed + carry + both detectors + `m=0..5` smooth rank profiles + isotonic invariants, but 2-stage reference-only MAP nuisance calibration with AR(1) smoothing. Fails **30/30** SLA checks (`-6.57%` to `-94.39%` beyond ceilings; pool `-21.93%` to `-64.30%`). |
| **Control 5: `r1_winner` (archived Round 1 winning strategy)** | **0.0** | 9 / 39 | 5 / 8 | `0.114878 / 0.175223 / 0.029487 / 0.058949 / 0.152840 / 0.145826` | Archived `gpt-6.2-sol medium` Round 1 winning code fails **30/30** SLA checks by `-377.5%` to `-1170.6%`. |

All 5 wrong controls (exceeding the `>= 4` requirement and verifying `r1_winner` fails `0.0`) fail decisively.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker -p tasks/bme-237-ismb-fast-and-scalable-wasserstein -a {oracle,nop}` on the final frozen `tests/`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `39/39` passed, `0` exceptions, `total_verify_sec = 95.615 s` (`scored_total_sec = 76.498 s / 600 s`, `gen_sec = 9.656 s`, `stream_sec = 66.841 s`), `peak_rss_mib = 809.28 MiB / 3072 MiB`.
  - Timeout margin: `720.0 / 95.615 = 7.53x` (`>= 4x` satisfied).
  - Max physical invariant violations: `bounds=0.0`, `markers=0.0`, `dose_mono=0.0`, `time_mono=0.0`, `rank_order=6.22e-15 <= 1e-8`; equivariance max diff `0.00e+00 <= 1e-8`.
- **Harbor `nop`**: `reward.txt = 0.0`, `14/39` passed (`25/39` failed), `0` exceptions, `total_verify_sec = 20.540 s`, `peak_rss_mib = 553.15 MiB`.

### Oracle vs Strong Baseline vs Contract Ceilings (Final Frozen Verifier)

| Regime / Metric | Oracle | Strong Baseline | Contract Ceiling | Oracle Headroom | Strong Baseline Margin |
|---|---:|---:|---:|---:|---:|
| `capture_shift` — Miss | 0.010887 | 0.020345 | 0.015047 | +27.65% | -35.21% |
| `capture_shift` — Work | 0.012359 | 0.021437 | 0.016719 | +26.08% | -28.22% |
| `capture_shift` — Local | 0.002910 | 0.005191 | 0.004338 | +32.91% | -19.67% |
| `capture_shift` — Dose | 0.006644 | 0.009921 | 0.009143 | +27.33% | -8.51% |
| `capture_shift` — Flux | 0.016840 | 0.032369 | 0.021711 | +22.44% | -49.09% |
| `capture_shift` — Excess | 0.011338 | 0.021563 | 0.016201 | +30.02% | -33.10% |
| `optical_jump` — Miss | 0.010454 | 0.019198 | 0.014540 | +28.10% | -32.04% |
| `optical_jump` — Work | 0.012898 | 0.021112 | 0.016447 | +21.58% | -28.36% |
| `optical_jump` — Local | 0.002766 | 0.004768 | 0.004057 | +31.82% | -17.53% |
| `optical_jump` — Dose | 0.006472 | 0.009364 | 0.008787 | +26.34% | -6.57% |
| `optical_jump` — Flux | 0.016737 | 0.031971 | 0.020970 | +20.19% | -52.46% |
| `optical_jump` — Excess | 0.011353 | 0.020318 | 0.015080 | +24.71% | -34.73% |
| `crowded_wells` — Miss | 0.013181 | 0.022329 | 0.017131 | +23.06% | -30.34% |
| `crowded_wells` — Work | 0.014680 | 0.022187 | 0.018784 | +21.85% | -18.12% |
| `crowded_wells` — Local | 0.003304 | 0.005352 | 0.004683 | +29.45% | -14.29% |
| `crowded_wells` — Dose | 0.008312 | 0.011921 | 0.010794 | +22.99% | -10.44% |
| `crowded_wells` — Flux | 0.019381 | 0.031391 | 0.024161 | +19.78% | -29.93% |
| `crowded_wells` — Excess | 0.013314 | 0.021529 | 0.018612 | +28.47% | -15.67% |
| `sparse_reference` — Miss | 0.012938 | 0.032970 | 0.017665 | +26.76% | -86.64% |
| `sparse_reference` — Work | 0.016965 | 0.037605 | 0.022488 | +24.56% | -67.22% |
| `sparse_reference` — Local | 0.003112 | 0.007886 | 0.004747 | +34.44% | -66.12% |
| `sparse_reference` — Dose | 0.007333 | 0.014844 | 0.010316 | +28.92% | -43.90% |
| `sparse_reference` — Flux | 0.020385 | 0.051973 | 0.026736 | +23.76% | -94.39% |
| `sparse_reference` — Excess | 0.013218 | 0.034803 | 0.019516 | +32.27% | -78.33% |
| **Pool — Miss** | **0.011926** | **0.024332** | **0.015911** | **+25.04%** | **-52.92%** |
| **Pool — Work** | **0.014339** | **0.026513** | **0.018435** | **+22.22%** | **-43.82%** |
| **Pool — Local** | **0.003030** | **0.005927** | **0.004380** | **+30.82%** | **-35.32%** |
| **Pool — Dose** | **0.007227** | **0.011711** | **0.009605** | **+24.76%** | **-21.93%** |
| **Pool — Flux** | **0.018404** | **0.037936** | **0.023089** | **+20.29%** | **-64.30%** |
| **Pool — Excess** | **0.012343** | **0.025261** | **0.017138** | **+27.98%** | **-47.40%** |

## 5. Hygiene & Verdict
- Temporary Docker verification image `bmebench-b-bme-237-ismb-fast-and-scalable-wasserstein:verify` removed; zero orphaned containers remaining.
- Zero control files placed under `tasks/bme-237-ismb-fast-and-scalable-wasserstein/`.
- **Status**: `ready_for_c`.
