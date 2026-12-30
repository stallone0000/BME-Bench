# Round 2 engineering report

## Decision

Ready for independent Role B review. The oracle passed all 45 checks on development and fresh validation, twice on each cohort. All five required negative controls scored 0.0 in Docker. Headroom across both pooled and worst-regime limits on both cohorts was 17.69% to 21.92%. The slowest final oracle verification took 110.114 seconds, giving 5.45× margin under 600 seconds. The archived B and C reports concern Round 1. I read the complete B report before editing. This report covers Role A self-verification.

## Scope and physical coupling

The four frozen starter modules are byte-identical to the Round 1 archive. PROVENANCE.md maps the local source at 53bc5dbad9313717320452b6b6d0e43656e4f903 to the image conditioning branch and visual-space kernels. The solver calibrates signed voxel weights and reconstructs one field per identity through the existing BrainMoEMulti and ExpertRouter interfaces. The field drives the shared projection, residual mixers, four binary routing levels and time and space attention. The probe has synthetic weights. The acquisition parameters and thresholds define engineering phantoms, with no clinical claims or claim to reproduce measured performance on the paper's dataset.

A single subject now couples three distinct mechanisms.

* Fast adaptation starts afresh in each run. Slow load incorporates the final drive and survives the rest interval into the next test run. Three stimulus permutations put the same field in different histories. Even a censored response can alter the suppression of a later presentation in another run.
* Drive energy and accumulated vascular load determine how much signed amplitude leaves its source. The complementary local and delayed paths conserve amplitude before convolution. The delayed path uses the source vascular class and arrives at a different voxel. Scanner mixing acts on the sum of both paths at readout time.
* A navigator segment has six possible joint states. Each combines one of two leakage trajectories with one of three phase shifts of the aliased plane. The partner permutation changes, with signed pair sums conserved at every volume. This readout clock is independent of tracker epochs. Nuisance, low-rank physiology, irregularly censored AR noise and unmarked slab faults act in scanner coordinates.

The evaluation is offline and CPU-only. The 3072 MiB summed RSS ceiling and per-call deadlines apply in addition to the two-core Docker budget. Exact gaze, full map consistency, probe identity and conditioning consistency are hard gates. A smooth estimate can lose field edges and change expert selection. A change in calibration can partly compensate a field error in observed BOLD while distorting slow load. The six separate measurements preserve those tradeoffs.

## Archived strategy

The recorded trial was ageDu6f in the Harbor job ending in 1798617916. The restore script in a-controls/r1_winner reconstructs both code writes, starter wiring and the last patch. The helper SHA-256 is 8e179ecbe0ee68156f7748fec6e725e07bc0640357f89ec61228316f865c0a7b. The archived Docker replay matched all 36 logged subject metric vectors and the entire unrounded metrics object of the original Harbor verifier. The replay wrapper's optional peak-bytes and reward echo lines were blank due to early shell expansion. The verifier summary and JSON were captured intact. The wrapper was corrected for Round 2.

Exactly the same three source files produced 24 complete scored outputs in Round 2, passed 5/24 subject hard checks and recovered 5/24 complete origin arrays. The solver passed syntax, probe, smoke, component, replay and resource checks. It exceeded all six pooled limits and all six numerical ceilings in each of 6/6 regimes. Both Docker executions of this negative control failed the same 31 checks. Between them, one subject in the fourth regime varied in the last displayed decimal for edge and conditioning errors. The largest pooled change was 4.96e−8 or less. Both oracle cohorts reproduced exactly. Its model contains single-run contrast adaptation and a fixed partner arrangement. Its robust noise precision, registration search and iterative nonlinear fit cannot explain vascular transport, changing paired-plane displacements and cross-run memory.

## Reference implementation

The oracle eliminates temporal nuisance in an irregular AR metric and applies low-rank spatial precision. Slab impulse detection starts from temporal prediction residuals. Missing coordinates enter the same normal system as the tuning or field updates. A second residual check removes false positives from changing readout geometry and recovers missed impulses. Initial phase estimates come from pair correlations. Subsequent segment replacements compare all phase and leakage choices in the projected residual. The first repetition anchors tracker registration. A matrix-free joint Gauss–Newton solve with block preconditioning propagates perturbations through both pools, both response paths and the terminal state. The reverse pass brings later-run residuals back to earlier events.

The private mechanisms run checks the independent Cartesian map, direct event recurrence, simultaneous signed split, pair sum, all three run derivatives and the joint adjoint identity. It also counts actual routing calls and perturbs fields and context. The test subject required 15 expert routing calls, four time attention calls and 16 spatial attention calls. The map and tissue discrepancies were below 2.4e−15 and signed pair sums agreed to 4.5e−16. The joint adjoint residual was below 2.4e−15 and finite-difference derivative errors were below 7.2e−10. Resetting slow load changed later-run BOLD by 17.92% and 16.18% on the diagnostic subject. See results/r2/final/mechanisms.log.

## Calibration and held-out verification

The six regimes stress delayed transit, long recovery, frequent alias shifts, clustered censoring with slab faults, rapid peripheral stimulation and combined interference. Each has four subjects. This allocation replaces the earlier 12 groups of three to support the more expensive coupled solve while averaging four independent observations per stress condition. The public smoke has no physiological accuracy targets.

The pilot and calibration files in results/r2 document pre-lock estimates under provisional limits. A high-load earlier calibration took 187.374 seconds. Fusing scanner and impulse products, reusing the calibration estimate and reducing inner iterations cut cost. Refining test faults after tissue fitting reduced development worst-regime BOLD error from 0.06230 to 0.05409 in the pilots. A first validation pass at base 391932632 passed all checks but had 28.18% slack on the worst-regime conditioning score. I retained it as recalibration evidence and tightened the six maximum-regime ceilings, leaving the pooled limits, solver, subjects, generator and scoring code unchanged. Under the final ceilings the same recorded values have 15–24% margin on all binding metrics. The final task was hashed before drawing the new unseen cohort. Base seeds are 34962052 for development and 774302991 for validation. For each regime index i and subject index j the seed is base + 1000i + 17j. The private validation launcher changes subject seeds while calling the same verifier. The report labels the fresh cohort holdout in the run tables. Both repeated runs reproduced every recorded subject metric and every unrounded regime and pooled score exactly. In-worker replays reproduced W, M, O, X and C with zero maximum discrepancy.

Headroom is 100 × (1 − error / limit). For each maximum-regime ceiling the binding error is the largest of the six four-subject means. Pooled scores weight regimes equally. Scores below are rounded only for display.

| Axis | Statistic | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| W | pooled | 0.0433 | 0.034066 | 21.33% | 0.035059 | 19.03% |
| W | worst_regime | 0.0468 | 0.036703 | 21.57% | 0.038520 | 17.69% |
| X | pooled | 0.1955 | 0.155895 | 20.26% | 0.156171 | 20.12% |
| X | worst_regime | 0.205 | 0.162598 | 20.68% | 0.162087 | 20.93% |
| diff | pooled | 0.371 | 0.296923 | 19.97% | 0.296398 | 20.11% |
| diff | worst_regime | 0.382 | 0.303473 | 20.56% | 0.300670 | 21.29% |
| S | pooled | 0.0438 | 0.034461 | 21.32% | 0.035092 | 19.88% |
| S | worst_regime | 0.0473 | 0.037504 | 20.71% | 0.038681 | 18.22% |
| D | pooled | 0.0625 | 0.049768 | 20.37% | 0.050049 | 19.92% |
| D | worst_regime | 0.0675 | 0.054090 | 19.87% | 0.053738 | 20.39% |
| C | pooled | 0.139 | 0.110368 | 20.60% | 0.108530 | 21.92% |
| C | worst_regime | 0.1475 | 0.119914 | 18.70% | 0.118644 | 19.56% |

## Docker controls

| Run | Reward | Checks passed | Regimes above limits | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|
| replay | 1.0 | 63/63 | 0 | 383.210 | 1482.67 |
| dev | 1.0 | 45/45 | 0 | 60.716 | 1293.53 |
| holdout | 1.0 | 45/45 | 0 | 94.802 | 1302.66 |
| dev_repeat | 1.0 | 45/45 | 0 | 110.114 | 1297.68 |
| holdout_repeat | 1.0 | 45/45 | 0 | 76.291 | 1291.95 |
| r1_winner | 0.0 | 14/45 | 6 | 370.673 | 1482.77 |
| strong_competent_baseline | 0.0 | 33/45 | 6 | 65.570 | 1298.57 |
| decoupled_or_static | 0.0 | 33/45 | 6 | 95.447 | 1289.34 |
| standalone_bypass | 0.0 | 43/45 | 0 | 79.493 | 1260.01 |
| nop | 0.0 | 6/45 | — | 6.325 | 1111.44 |
| run_reset | 0.0 | 35/45 | 6 | 85.414 | 1306.84 |

| Run | W | X | Edges | Slow load | Tissue BOLD | Conditioning |
|---|---:|---:|---:|---:|---:|---:|
| dev | 0.034066 | 0.155895 | 0.296923 | 0.034461 | 0.049768 | 0.110368 |
| holdout | 0.035059 | 0.156171 | 0.296398 | 0.035092 | 0.050049 | 0.108530 |
| r1_winner | 0.480926 | 0.670835 | 0.931890 | 0.749193 | 0.508271 | 0.741409 |
| strong_competent_baseline | 0.179601 | 0.236311 | 0.419301 | 0.149989 | 0.128370 | 0.153439 |
| decoupled_or_static | 0.152335 | 0.343299 | 0.574362 | 0.143798 | 0.175705 | 0.261460 |
| standalone_bypass | 0.034066 | 0.155895 | 0.296923 | 0.034461 | 0.049768 | 0.110368 |
| run_reset | 0.034066 | 0.198502 | 0.337444 | 0.078462 | 0.099067 | 0.220978 |

* The strong baseline fits the two pools including between-run carry, delayed responses, drainage permutation, phase, leakage, correlated noise, faults and full field prior. It approximates the state-dependent routing fraction by its per-voxel equilibrium at normalized energy 0.30. It recovered 24/24 complete origin arrays and passed 24/24 subject hard checks. Its accuracy failed in 6/6 regimes.
* The static alternative uses the strongest full-run paired-plane coherence for one phase per run. It keeps time-varying leakage and the full physiological model.
* The standalone control implements the entire numerical pipeline directly in forward. Its scores equal the oracle's. The AST and component checks reject this bypass of the required extension points.
* The additional run_reset ablation assumes complete washout at each test boundary in both the forward and adjoint equations. Calibration error is unchanged. It scored 0.0 with 6/6 regimes above limits.
* The untouched starter fails on missing method bodies. It has no numerical scores.

## Reproduction and scope of review

Run the private verify script with arguments build, replay, dev, holdout, dev_repeat, holdout_repeat, r1_winner, strong_competent_baseline, decoupled_or_static, standalone_bypass, nop, run_reset and mechanisms. Use the saved validation seed. Run audit.py for the public manifest and make_report.py to check task hashes, the archived comparison, numerical margins, negative controls, resources and repeatability. The JSON and logs are in results/r2/final. Earlier runs remain in results/r2. The verification image is local to the audit and is removed after use. A-STATUS.json includes the final task and evidence summary.

The Docker runs used the arm64 neuro-signal base, two CPUs, four two-thread caps, a 3 GiB container limit, no network and automatic removal. The worker receives read-only inputs and returns JSON metadata with numeric blocks on private pipes. The parent holds truth and uses a clean frozen model. The shared root environment assumes cooperative task code. The audit covers text anonymity, public hashes and absence of binary or linked files in the task. The local private authoring directory contains identifying provenance and must stay outside the agent workspace.
