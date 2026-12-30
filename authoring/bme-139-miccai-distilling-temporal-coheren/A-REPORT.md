# Role A Round 1 Real-BME-Systems Hardening Report (`ready_for_b`)

## 1. Forensic Post-Mortem of Round 0 (`gpt-6.2-sol medium` Win Mechanism)

In Round 0, `gpt-6.2-sol medium` solved the task (`reward = 1.0`, `146/146` checks, pooled `[0.02708, 0.01269, 0.00913, 0.02769, 0.08382]`, outperforming even the Round 0 oracle). We reconstructed its exact winning submission byte-for-byte from `trajectory.json`, verified exact numeric reproduction on Round 0 (`case 0: [0.00998, 0.007648, 0.005621, 0.015967, 0.05285]`), and preserved it verbatim in `a-controls/r0_winner/`.

Its victory exploited four structural weaknesses of Round 0:
1. **Static 2D speckle sheet & global polynomial motion**: Round 0 used a single static 2D scatterer field plus i.i.d. noise and a 6-parameter global aperture deformation. `r0_winner` fit a single stiff global quartic Legendre polynomial across the entire 80x96 frame and averaged all 10 frames into a single global non-causal speckle atlas (`_sweep_fit`).
2. **Static star-shaped material anatomy**: Round 0 held `Z(u, v)` constant in material coordinates and disclosed a star-shaped radial formula. `r0_winner` averaged all 10 warped frames into one static `mean_logit` and `atlas`, fit a hardcoded parametric `_radial_model`, and isolated transient drift effortlessly because `aligned[t] - mean(aligned)` had zero anatomical change.
3. **Full-window acausal conditioning & 12-channel linear shortcut**: `r0_winner` used full-window future lookahead in both `register` and `repair`, treated `restored` as a near-identical copy of `teacher`, and even called `adapt()` inside `repair()` (`_condition_target`) over the entire sequence to steer the 12-parameter linear residual head.
4. **12-easy-regime pooled cushion**: 12 of 16 Round 0 regimes had mild additive speckle (`motion ~ 0.011`), creating a 5x pooled-vs-regime slack gap (`0.036` vs `0.180`).

## 2. Substantive Round 1 Real-BME-Systems Structural Escalation

Preserving 100% upstream MICCAI 2026 DTC-TRUS (`dydevelop/dtc-trus` commit `70c2a742619b805201c9a4640ceae51fe48cbf4a`) repo grounding (`BCEDiceLoss`, bilinear flow pull `_warp_with_flow`, `knowledge_distillation_loss`, `masked_avg_pool`, `get_adaptive_threshold`, NOC residual-weighted temporal consistency, dual-scale local FG / global BG prototype cosine alignment, and starter Farneback utilities) AND keeping exact backward-compatible entry points (`register(images)` and `repair(images, teacher, restored, features, flow)`), Round 1 introduces four coupled real-BME structural killers:

1. **Strict Causal Intraoperative Streaming (Zero Future Lookahead)**:
   - `flow[k]` must depend solely on `images[:k+2]`, and `soft[t]` must depend solely on `(images[:t+1], teacher[:t+1], restored[:t+1], features[:t+1], flow[:t])`, supporting arbitrary sequence length `T >= 2`.
   - Enforced mechanically via 12 per-regime causality audits (6 future-frame perturbation audits + 6 prefix-truncation audits across cutoffs `c in {4, 5, 6, 7}`, tolerance `<= 1e-5`).
2. **Multi-Compartment Non-Rigid TRUS Biomechanics + 3D Volumetric Elevation Sweep + Probe-Stationary Ring-Down**:
   - Exact invertible 3-stage diffeomorphism: global probe rigid/compression/flexure + **localized non-polynomial posterior transducer-tip indentation with lateral Poisson bulging** + **volume-preserving periprostatic fascial sliding/shear** outside the gland (`det(J) = 1` shear layers, smooth overall `det(J) in [0.55, 1.55]`).
   - **3D volumetric elevation speckle**: continuous Gaussian elevation-beam slicing along non-uniform pullback `w(t)`; adjacent frames correlate well while distant frames decorrelate completely (killing static multi-frame speckle atlases).
   - **Probe-stationary near-field reverberation & ring-down clutter** anchored in sensor coordinates `(x, y)` (dragging naive optical flow toward zero).
   - **Evolving 3D concave/bilobar prostate SDF**: `Z(u, v, t)` is the true signed Euclidean distance in material pixels to a smoothly evolving 3D gland cross-section (tapering/expanding area, shifting centroid, crescent/posterior median-sulcus concavity), breaking static-shape averaging and star-shaped parametric models.
3. **24-Channel Acoustic-Envelope-Gated Single-Frame Adaptation + Flip-Asymmetry + Abrupt Mid-Sweep Regime Shifts**:
   - `src/engine.py` upgrades `deploy(images, teacher, features, w)` to a single-frame 24-channel acoustic-gated residual head (`expand_features` concatenating `features` and `acoustic_gate(images) * features`, zero temporal context at deployment), with curvature-preconditioned 10-step updates minimizing balanced `BCEDiceLoss` + soft BCE + KD + NOC temporal + dual-scale prototype alignment.
   - `teacher` and `restored` carry persistent, transient, **abrupt mid-sweep coupling/gain shift**, and **acoustic-envelope-gated** errors (including localized shadow-cone attenuation modes), plus **flip-asymmetric directional bias** appearing with opposite sign between original and horizontally flipped views.
4. **Six Tightly Competing Pareto Axes + Hard Betti Topological & Diffeomorphic Barriers across 12 Balanced Hard Regimes**:
   - 12 balanced clinical TRUS stress regimes x 8 cases = `96` independent cases (`T_cal = 12`, `T_dep = 10`) + `12` causality audits + `12` regime checks + `1` pooled check + `1` execution/integrity check = **`122` mandatory checks**.
   - **6 competing axes**: `motion` (active-zone Euclidean displacement), `strain` (active-zone Frobenius deformation-gradient error `||grad(flow) - grad(true_flow)||_F`), `supervision` (causal boundary-band soft-label MAE), `overlap` (deployment Dice-complement error), `flicker` (deployment material-transported excess probability jitter), and `tail` (deployment 95th-percentile boundary-band calibration error).
   - **Hard per-case barriers**: `det(J) in [0.55, 1.55]`, **Betti topological invariance (`beta_0 = 1, beta_1 = 0`)** on every deployed frame, `|area_ratio - 1| <= 0.10`, single-frame `overlap <= 0.065`, finiteness, and strict causality.

## 3. Monte Carlo Calibration & Final Dual-Lock SLOs

Calibrated via a 6-seed (`576`-case, `5,760`-deployed-frame) parallel Docker sweep (`r1-dev/calib3/`, `0` safety/topology failures across all 576 cases) and 5,000-draw bootstrap, then verified on the production hidden CSPRNG seed (`133522920`) plus 3 brand-new unseen CSPRNG validation seeds (`997834960`, `1486352812`, `2124618879`):

| Axis | Pooled Cap | Dev (`133522920`) Pool / HR | Regime Cap | Dev (`133522920`) Worst / HR | 3 Unseen Seeds Pool HR | 3 Unseen Seeds Worst HR |
|---|---:|---|---:|---|---|---|
| `motion` | `0.151` | `0.12182` (`19.32%`) | `0.190` | `0.15126` (`20.39%`, `compound_motion`) | `19.40% – 20.38%` | `19.74% – 21.11%` |
| `strain` | `0.0195` | `0.01555` (`20.25%`) | `0.0294` | `0.02345` (`20.24%`, `compound_motion`) | `20.58% – 21.09%` | `19.85% – 21.54%` |
| `supervision` | `0.0390` | `0.03123` (`19.91%`) | `0.0510` | `0.04084` (`19.92%`, `compound_artifact`) | `18.61% – 19.75%` | `15.64% – 16.52%` |
| `overlap` | `0.0158` | `0.01223` (`22.60%`) | `0.0216` | `0.01584` (`26.68%`, `double_echo`) | `18.82% – 20.63%` | `15.31% – 21.71%` |
| `flicker` | `0.0430` | `0.03447` (`19.84%`) | `0.0520` | `0.03950` (`24.04%`, `double_echo`) | `18.51% – 21.14%` | `18.93% – 26.50%` |
| `tail` | `0.152` | `0.11820` (`22.24%`) | `0.202` | `0.15353` (`23.99%`, `double_echo`) | `19.61% – 21.31%` | `18.81% – 22.42%` |

- **All 5 Oracle Docker runs** (`oracle_dev_1`, `oracle_dev_2` repeat, `oracle_val_1..3` unseen CSPRNG seeds) pass **`122/122` (`reward = 1.0`)**.
- **Determinism**: `oracle_dev_1` vs `oracle_dev_2` and final post-edit oracle matched **bit-for-bit** across all 96 case records, all 12 causality records, and all 13 family summaries.
- **Runtime & memory**: Standalone offline Docker (`--network none --cpus 2 --memory 4g`) completed in **`104.31 s – 119.59 s`** (`5.02x – 5.75x` runtime headroom on `600 s`), peak sampled RSS **`1.22 GiB`** (`1,314,086,912 B < 3 GiB`).
- **Safety extrema across all 384 dev+val cases (`3,840` deployed frames)**: `det in [0.652, 1.500]`, `ar_max = 0.0875 <= 0.10`, `ov_max = 0.0457 <= 0.065`, **`topo = 384/384 (100%)`**, **`causal_max = 0.0`**.
- **Smoke check**: `python3 /workspace/smoke.py` passed (`Interface OK`) on both starter and oracle.

## 4. Self-Adversarial Wrong-Control Matrix (7 Controls, Offline Docker `test.sh`)

| Control | Pass / 122 | Reward | Causality Fails | Regimes Failed (`>= 2` axes) | Pooled Axes Failed |
|---|---:|---:|---:|---|---|
| **`r0_winner`** (verbatim Round 0 winning solver) | `0/122` | **`0.0`** | `12/12` | `12/12` (crashes on 24-ch `adapt` in `_condition_target`) | Rejected |
| **`r0_winner_nocond`** (Round 0 winner w/o `_condition_target`) | `83/122` | **`0.0`** | **`12/12`** | **`12/12` (`10/12` on `>= 2` axes)** | **`6/6`** (all 6 axes) |
| **`strong_competent_baseline`** (upgraded causal 24-ch RLS + Polar DP + DIS) | `85/122` | **`0.0`** | `0/12` (causal OK) | **`12/12` (`12/12` on `>= 2` axes)** | **`5/6`** (`strain`, `supervision`, `overlap`, `flicker`, `tail`) |
| **`strong_r1_linear`** (upgraded causal 12-ch RLS + scalar shift + DIS) | `41/122` | **`0.0`** | `0/12` (causal OK) | **`12/12` (`12/12` on `>= 2` axes)** | **`5/6`** (`strain`, `supervision`, `overlap`, `flicker`, `tail`) |
| **`decoupled_or_static`** | `13/122` | **`0.0`** | `0/12` | **`12/12` (`12/12` on `>= 2` axes)** | **`6/6`** (all 6 axes) |
| **`standalone_bypass`** (modifies fixed `pipeline.py`) | `0/122` | **`0.0`** | `12/12` | Rejected (`source integrity`) | Rejected |
| **`nop`** (untouched starter) | `0/122` | **`0.0`** | `12/12` | Rejected (`source integrity`) | Rejected |

## 5. Anonymity, Hygiene & Handoff

- **Day-1 anonymity scan** across all files in `tasks/bme-139-miccai-distilling-temporal-coheren/`: **`0` matches** (paper title, 8 authors, venue, arXiv ID, datasets, GitHub/repo slugs, usernames, hostnames, internal paths, mirrors, round labels).
- **Docker hygiene**: Temporary tag `bmebench-a-bme-139-miccai-distilling-temporal-coheren:r1` removed (`docker rmi -f`) and verified absent (`0` matches).
- **Artifacts updated**: `PUBLIC-HANDOFF.md` (all 13 SHA-256 digests), `A-REPORT.md`, `A-STATUS.json` (`ready_for_b`, `round: 1`).
