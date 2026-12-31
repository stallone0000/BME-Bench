# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-208-neurips-spera-spherical-prior-eeg` (Round 2 — Post-Repair)

- **Verdict**: `ready_for_luna`
- **Audit Score**: **97 / 100**
- **Defects**: `0`
- **Harbor 0.28.0 Receipts Verified**: `oracle = 1.0` (`54/54` checks, `68.044s`, `602.57 MiB` RSS, `0` exceptions), `nop = 0.0` (`0` exceptions)
- **Real-Systems Verified**: `true`
- **Anonymity Clean**: `true`

---

## 0. Verification of Prior `needs_b_repair` Resolution (PASS)

The false-negative verifier defect documented in `C-FINAL-REPORT.md` (PyTorch `register_forward_hook` rejecting legitimate direct `self.forward(...)` calls) has been cleanly resolved in `tests/run_verify.py`:

- Replaced `kernel.register_forward_hook(...)` in both `_run_lead_field_calibration` (L298) and `_execute_recording` (L408) with `_ForwardCallTracker(PairwiseLegendreBias_cls, kernel)` (L219–247), a context manager wrapping `cls.forward` with guaranteed restoration in `__exit__`.
- Verified dispatch-agnostic tracking: intercepts `inst is target` identically across `self(...)`, `self.forward(...)`, and `PairwiseLegendreBias.forward(self, ...)`.
- Added a mathematically sound negated-output response-usage probe in `_run_lead_field_calibration` (L311–348): since negating `forward()`'s output flips `(bias - mean) / std` to `-G_ref`, checking `||G_neg + G_ref||_inf <= 2e-5` rejects dummy no-op `self.forward(...)` calls (`ctrl2b_dummy_forward_ignore_response`: err `4.117e+00 > 2e-5`, `reward = 0.0`) while passing all three legitimate dispatch forms (`ctrl3` and `ctrl6` use direct `self.forward(...)` and pass all 24 non-score checks including `8/8` calibration and `antibypass_forward_hook`).
- Verified `b-controls-r2/test_dispatch.py` covers all 6 dispatch/anti-bypass unit cases (`legit_module_call`, `legit_direct_self_forward`, `legit_class_forward`, `bypass_standalone_numpy`, `bypass_dummy_forward_ignored`, `bypass_wrong_instance_forward`).

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication Year | `seed_spec.json` `pub_year = 2026` (NeurIPS 2026, arXiv:2610.10571v2, 3 Nov 2026) | PASS |
| `paper.pdf` on disk | Valid `PDF document, version 1.7` (14 MiB, 48 pages) at `authoring/.../paper.pdf` | PASS |
| `paper.txt` on disk | `169,322` chars (`>= 14,000` required) at `authoring/.../paper.txt` | PASS |
| `PROVENANCE.md` mapping | Maps Paper §3, §3.1 Fig 1 Eq 1, §3.2, §3.3 Eqs 2–4, §3.4 Eqs 5–6, §4.1–4.5, Appendices C.1/D/F.2–5/H.1–2, Table 25 to concrete upstream files (`spera/encoder.py`, `spera/layers.py`, `spera/spatial.py`, `spera/config.py`, `spera/rsreg.py`, `spera/masking.py`, `spera/pretrain/utils.py`, `spera/pretrain/trainer.py`, `quickstart.py`) | PASS |
| `upstream-repo/` & `head_sha` | Exact git HEAD `8fcefeda3d5021148376ac82599f6219a6f5f732` verified via `git rev-parse HEAD`, matching `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive Upstream Integration | `environment/eeg/` vendors 898 LOC directly from `upstream-repo/spera/` (`config.py`, `layers.py`, `spatial.py`, `encoder.py`, `views.py`). Critical execution path strictly enforces `PairwiseLegendreBias.forward` invocation and output consumption (`ctrl2_standalone_bypass` and `ctrl2b_dummy_forward_ignore_response` both score `0.0`), and scores ensembles via frozen `EEGEncoder`, `encode_teacher_targets`, and `compute_logspec_view` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Full-tree case-insensitive scan** over `tasks/bme-208-neurips-spera-spherical-prior-eeg/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 matches** for paper title, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URL, `http://`/`https://`, or license/copyright notices.
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"` verified.
  - No `[verifier.environment]` block present.
  - Resource limits cleanly specified (`cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Fixed-module digest integrity**: All 4 fixed module SHA-256 digests in `tests/run_verify.py` match `environment/eeg/` byte-for-byte, and `diff -ru environment/eeg tests/ref_eeg` confirms exact equality.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)

- **Authentic Biomedical Engineering Computation**:
  - Genuine causal, packet-by-packet mobile EEG neural signal recovery grounded in the upstream spherical-prior Legendre geometry and hybrid spatiotemporal EEG transformer.
  - Tightly couples spherical Legendre lead-field projection (`F(cap)` vs target grid `G = F(xyz)`), unreported 3-route bipolar montage switching with unreliable `hint` and route-dependent baseline retention (`beta(q) = alpha, alpha^1.18, alpha^0.84`), persistent per-electrode high-pass charge memory `H` across absent electrodes and tree rewiring, narrowband 50/60 Hz mains oscillator pickup, ocular (`uE`) and persistent motion (`drive w`) contamination, amplifier rail censoring (`rails`), contact-fault + burst-clock renewal/retention dynamics (including route-change forced renewal), and calibrated ensemble generation scored on waveform, frozen `EEGEncoder` latent features, spectral relational Hellinger distance, log-power CRPS, and diagnostic Brier scores.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2-thread BLAS/PyTorch hygiene, and runs 100% offline deterministically.
  - Peak RSS during full verification is `602.57 MiB` (`<= 3072 MiB` limit); elapsed time is `68.044s` (`<= 580s` internal deadline, `8.82x` margin against `600s` outer timeout).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit (PASS)

- **Anti-Shortcut**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. `CONTRACT.md` specifies the physical generative law, interface, and grading formulas without leaking closed-form solver recipes.
- **Oracle Cleanliness**: `solution/solve.sh`, `solution/field.inc`, `solution/recover.inc`, and `solution/inference.py` contain zero references to `/tests/`, `ref_eeg`, or evaluation internals; deterministic per-recording RNG initialized on `index == 0` guarantees exact replay (`0.00e+00` diff across all replay/causality checks).
- **Fairness & Oracle Headroom**:
  - Every tested requirement, unit/coordinate convention, hard invariant, metric formula, and passing ceiling is explicitly specified in `instruction.md` + `environment/CONTRACT.md`.
  - All 30 continuous population/axis metrics achieve **`+18.78%` to `+50.04%`** oracle headroom (`>= 15%` required; minimum is `traction_relation` at `+18.78%`).
- **Role B Wrong-Control Verification** (independently verified against post-repair `authoring/.../b-controls-r2/logs/*/results.json` & `reward.txt`, all executed after `run_verify.py` repair):
  1. `nop` (Harbor): `reward = 0.0` (aborted cleanly on `NotImplementedError`).
  2. `ctrl2_standalone_bypass`: `reward = 0.0` (`14/54` passed; `0/8` calibration, `antibypass_forward_hook` FAIL, all 5 scored regimes FAIL).
  3. `ctrl2b_dummy_forward_ignore_response`: `reward = 0.0` (`23/54` passed; `antibypass_forward_hook` FAIL with negated-output err `4.117e+00 > 2e-5`, all 5 scored regimes FAIL).
  4. `ctrl3_decoupled_nomem`: `reward = 0.0` (`25/54` passed; passes all 24 non-score checks via direct `self.forward(...)`, fails 29/30 SLAs across all 5 populations).
  5. `ctrl4_strong_competent_hint`: `reward = 0.0` (`35/54` passed; competent Gaussian Kalman/RTS filter trusting noisy `hint`, nominal `alpha`, no rail censoring; fails 19/30 SLAs across all 5 populations).
  6. `ctrl5_round1_winning_strategy`: `reward = 0.0` (`31/54` passed; archived Round 1 winning strategy from `HARBOR-SOL62M-R1.json`; fails 23/30 SLAs across all 5 populations).
  7. `ctrl6_ultra_norail_nobeta_static`: `reward = 0.0` (`53/54` passed; passes all 24 non-score checks via direct `self.forward(...)`, fails `traction_contact`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Inspected directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps strictly newer than `tests/run_verify.py` edit at `2026-12-31 15:39:21 +0800`):

- **Oracle** (`bme-208-neurips-spera-spherical-prior-eeg-oracle/bme-208-neurips-spera-spherical__baTPLcK`, finished `2026-12-31 15:44:14 +0800`):
  - `verifier/reward.txt` = `1.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `reward_valid: true`
  - `verifier/results.json`: `54/54` checks passed across all 9 families (`integrity_and_antibypass` 7/7, `lead_field_calibration` 8/8, `boundary_and_invariants` 6/6, `causality_and_replay` 3/3, `regime_mobile` 6/6, `regime_frontal` 6/6, `regime_sparse` 6/6, `regime_traction` 6/6, `pooled_all_regimes` 6/6), `elapsed_sec = 68.044s`, `peak_rss_mib = 602.57 MiB`.
- **Nop** (`bme-208-neurips-spera-spherical-prior-eeg-nop/bme-208-neurips-spera-spherical__6K4Vop4`, finished `2026-12-31 15:44:41 +0800`):
  - `verifier/reward.txt` = `0.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `reward_valid: true`
  - `verifier/results.json`: clean early abort on `lead_field` `NotImplementedError`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`) (PASS)

1. **Dispatch-agnostic `forward()` tracking & response-usage probe (`tests/run_verify.py` L219–247, L298, L311–348, L408 vs `CONTRACT.md` L13)**: Accurately enforces `"Call the installed instance's forward method and use its response on each invocation"` for `self(...)`, `self.forward(...)`, and `PairwiseLegendreBias.forward(self, ...)` while catching both standalone and dummy-call bypasses.
2. **Route switching, `beta(q)`, and contact/burst renewal (`tests/physics.py` L286–329 vs `CONTRACT.md` L59–66)**: Exact match on `p_sw = 0.52 / 0.18`, `hint` 60/20/20 accuracy, `beta = alpha / alpha^1.18 / alpha^0.84`, forced renewal at gate 0 or route switch or unwired `prev_e`, retention probabilities `h`/`k`, and fresh per-gate stationary AR(1) fault process `s^2 r^|i-j|`.
3. **Electrode memory, rail clipping & 6-axis scoring (`tests/physics.py` L335–364, L579–659 & `tests/run_verify.py` L40–46 vs `CONTRACT.md` L68–96)**: Exact match on `V`/`Z`/`H_next` update order, clipping `Z` to `[-rails, rails]` without affecting `H`, float32/float64 precision boundaries, channel-major token selection, periodic Hann unnormalized rfft bins `1..45 Hz`, off-diagonal softmax Hellinger relation error, log-power CRPS, RMS Brier diagnostics, and all 30 numeric ceilings.

---

## Conclusion

Zero defects identified. The prior `needs_b_repair` verifier hook bug is completely resolved and verified across all legitimate dispatch forms and bypass controls, with fresh native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`). Approved as **`ready_for_luna`** (score **97/100**).
