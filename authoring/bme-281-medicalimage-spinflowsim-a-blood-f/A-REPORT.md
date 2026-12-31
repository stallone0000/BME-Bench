# Role A repair verification

## What changed

The unchanged Role B verifier passed 54/54 with reward 1.0 after the repair (repair/frozen.log). On R08, fraction MAE fell from 0.010780 to 0.000644 and diffusivity MAE from 0.028469 to 0.004953. Gain MAE fell to 0.000432 on R03, 0.000484 on R04 and 0.000623 on R12. The original limits gave 37.22% to 80.28% clearance. After the original run we tightened all twelve ceilings in the contract and the two matching dictionaries in tests/workload.py. No changes to cases, physics, seeds, aggregation or verifier logic. The earlier Role B report describes the prior version. New limits require independent review.

Both tissue updates now use the full inclusive domain, with a separate denominator safeguard at zero perfusion. A local median pilot downweights isolated spikes without restricting the amplitude of a coherent shift. For each shot we profile the interval coefficient jointly with intercept and slope by eliminating the affine columns. The search uses prefix sums on an eight-voxel mesh at full scale, then refines both edges at single-voxel resolution. The loss compares residuals with and without the predicted signal times the offset, including the squared signal factor. Tied complementary intervals favor the shorter support. Robust refits center affine coefficients over phases after localization. The thermal threshold controls detection, with no amplitude cap on the step. Only a numerical diagonal of 1e-10 stabilizes the affine solve.

The solver alternates these fields with continuous adjacent-knot fitting over all substrates, common anatomy selection and robust shared tissue updates. It refreshes the tissue-subtracted data before estimating flow from a periodic leave-one-phase-out posterior. The result is a simplex over knots with constant network marginal. Noise suppression competes with preserving branching changes, predicting unseen encodings and separating spatial gain from tissue and perfusion.

## Execution evidence

Every verification rebuilds 15 synthetic 3D microvascular graphs at 12 flow levels via the hash-checked 13,895-byte simulator prefix. The modified pressure-resistance relation, conservation solve, segment speeds, volume-stratified seeding, flow-weighted branch selection and translated periodic outlets generate 384-spin walks. The worker encodes all 15,120 signals. Its verified bank feeds the inverse method. Each of 36 acquisitions has 512 voxels, 8 phases and 78 shots. The trusted process separately computes the targets and unrounded losses. PROVENANCE.md maps the research source. These phantoms provide no clinical validation.

A separate Docker comparison against 15 stored upstream graph solutions gives maximum flow discrepancy 3.98e-17 mm³/s and speed discrepancy 1.42e-12 mm/s or smaller (repair/compare.log). Noiseless regression probes with affine drift up to ±0.16 before centering and ±0.24 steps of width 14–41, including both endpoints, give maximum gain error below 4.2e-13. The high-b fit recovers both endpoints of the tissue box to within 5.4e-11 (repair/probe.log).

## Continuous checks

Headroom equals 100 × (1 − MAE / ceiling). Peak is the largest of twelve three-acquisition regime means, independently per metric. Dev uses Role B's original draws. Fresh redraws every acquisition and shuffles call order. Stress also redraws the spin trajectories. An extra per-phase ablation passed the interim peak ΔC limit of 0.546 with 0.537615. We tightened that limit to 0.536 to require better temporal accuracy, reran the entire suite and added Holdout with new acquisition seeds after final freeze. All suites keep the graph geometry and gradient protocol fixed. These are unseen random draws within the specified phantom distribution. The two repeated runs per suite match exactly on all acquisition metrics and regime means.

| Lock | Quantity | Ceiling | Dev MAE | Margin | Fresh MAE | Margin | Stress MAE | Margin | Holdout MAE | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled | f | 0.000825 | 0.000650791941 | 21.12% | 0.000655106172 | 20.59% | 0.000658416569 | 20.19% | 0.000651807891 | 20.99% |
| pooled | d | 0.00481 | 0.00379823136 | 21.03% | 0.00384032021 | 20.16% | 0.00383798954 | 20.21% | 0.00382836514 | 20.41% |
| pooled | U | 0.157 | 0.124088243 | 20.96% | 0.124569996 | 20.66% | 0.126549501 | 19.40% | 0.123894732 | 21.09% |
| pooled | dC | 0.395 | 0.312362101 | 20.92% | 0.312829076 | 20.80% | 0.32173435 | 18.55% | 0.309084657 | 21.75% |
| pooled | R | 0.00385 | 0.00304354286 | 20.95% | 0.00305883705 | 20.55% | 0.00315564456 | 18.04% | 0.00305520405 | 20.64% |
| pooled | gain | 0.000603 | 0.000476012005 | 21.06% | 0.000477237027 | 20.86% | 0.000477189214 | 20.86% | 0.000478712935 | 20.61% |
| peak | f | 0.00105 | 0.000819360745 | 21.97% | 0.000831269191 | 20.83% | 0.000865714113 | 17.55% | 0.000849449729 | 19.10% |
| peak | d | 0.00629 | 0.00495289924 | 21.26% | 0.00496851037 | 21.01% | 0.00497091059 | 20.97% | 0.00493768708 | 21.50% |
| peak | U | 0.231 | 0.182418855 | 21.03% | 0.181746293 | 21.32% | 0.183559031 | 20.54% | 0.182058026 | 21.19% |
| peak | dC | 0.536 | 0.431827455 | 19.44% | 0.437258981 | 18.42% | 0.439345584 | 18.03% | 0.429302834 | 19.91% |
| peak | R | 0.00553 | 0.00436557182 | 21.06% | 0.00440035824 | 20.43% | 0.00454632101 | 17.79% | 0.00436931741 | 20.99% |
| peak | gain | 0.00079 | 0.000623203931 | 21.11% | 0.000623731383 | 21.05% | 0.000636147278 | 19.48% | 0.000613127259 | 22.39% |

## Discrete gates, resources and repetitions

Docker ran offline with the authorized ARM64 base, two CPUs, thread limits of two and a 3 GiB cgroup. Each full run checked the simulator prefix, readability, single import, entire bank, endpoint waveforms, all 36 acquisitions, 12 continuous gates and memory. Acquisition checks include finite output shapes, physical box bounds, simplex closure and phase-invariant anatomical mass (both tolerances 1e-6). Encoding tolerance is 1e-7. The worker received read-only arrays as nobody.

| Suite | Checks per run | Reward each | Max bank error | Max endpoint error | Verify seconds | Max container GiB |
|---|---:|---:|---:|---:|---|---:|
| dev | 54/54 | 1.0 | 2.22e-16 | 1.776e-15 | 31.796 / 44.352 | 0.2156 |
| fresh | 54/54 | 1.0 | 2.22e-16 | 1.776e-15 | 31.095 / 46.476 | 0.2168 |
| stress | 54/54 | 1.0 | 2.22e-16 | 9.992e-16 | 33.178 / 46.038 | 0.2143 |
| holdout | 54/54 | 1.0 | 2.22e-16 | 1.776e-15 | 31.684 / 40.852 | 0.2224 |

Harbor 0.28.0 ran both agents with forced builds in the main container. Oracle scored 1.0 (54/54 in 45.677 s of verification), nop scored 0.0 (3/5). Neither trial recorded a Harbor exception. The original worker may log a broken pipe on early exit after the starter raises NotImplementedError. The verifier records the failed encode check first. The longest final oracle verification was 46.476 s, giving 12.91× timeout headroom.

## Controls

The standalone control installs the complete solver in a separate module and leaves the upstream extension untouched. The static control combines high-b tissue fitting with a single flow estimate from temporal medians. The strong solver uses robust local linear spatial regression with Gaussian kernels and boundary correction, joint iterative tissue updates, continuous profile search and the same periodic inference as the oracle. It retains the full parameter range. The extra per-phase ablation keeps the repaired joint gain fit and fixed network, then returns per-phase flow likelihood maximizers without periodic refinement.

| Private control | Checks passed | Reward | Failed gates |
|---|---:|---:|---|
| nop | 3/5 | 0.0 | encode_full_bank_180x84, encode_edge_cases_endpoints_bipolar |
| standalone_bypass | 3/5 | 0.0 | encode_full_bank_180x84, encode_edge_cases_endpoints_bipolar |
| decoupled_or_static | 42/54 | 0.0 | sla_pooled_f, sla_peak_f, sla_pooled_d, sla_peak_d, sla_pooled_U, sla_peak_U, sla_pooled_dC, sla_peak_dC, sla_pooled_R, sla_peak_R, sla_pooled_gain, sla_peak_gain |
| strong_competent_baseline | 48/54 | 0.0 | sla_pooled_f, sla_peak_f, sla_pooled_d, sla_peak_d, sla_pooled_gain, sla_peak_gain |
| per_phase_ml | 53/54 | 0.0 | sla_peak_dC |

| Scored control | f | d | U | ΔC | R | Gain |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static pooled | 0.0060603023 | 0.015681836 | 2.6210941 | 3.5700563 | 0.053824877 | 0.044098966 |
| decoupled_or_static peak | 0.011078282 | 0.027593291 | 3.4341878 | 4.5683298 | 0.08149026 | 0.087931371 |
| strong_competent_baseline pooled | 0.0019870603 | 0.0071194519 | 0.13836033 | 0.33621245 | 0.0033683571 | 0.0034236989 |
| strong_competent_baseline peak | 0.00365995 | 0.01564089 | 0.20187108 | 0.46156301 | 0.0048238 | 0.0048674515 |
| per_phase_ml pooled | 0.00065079194 | 0.0037982314 | 0.12480205 | 0.32733627 | 0.0029226724 | 0.000476012 |
| per_phase_ml peak | 0.00081936075 | 0.0049528992 | 0.20594159 | 0.5376152 | 0.0046322325 | 0.00062320393 |

| Regime | Strong baseline metrics exceeding peak |
|---|---|
| R01_nominal_liver | f, gain |
| R02_low_snr_thermal | f, d, gain |
| R03_severe_receiver_drift | f, d, gain |
| R04_heavy_regional_motion | f, d, gain |
| R05_impulsive_spikes | f, gain |
| R06_severe_dropouts | f, d, gain |
| R07_hypoperfused_steatosis | f, gain |
| R08_hyperperfused_cirrhosis | f, d, gain |
| R09_pulsatile_saturation | f, gain |
| R10_multiharmonic_irregular | f, gain |
| R11_interleaved_protocol | f, gain |
| R12_combined_adversarial | f, d, gain |

The strong baseline exceeds at least two peak ceilings in 12 regimes. The per-phase ablation misses only the peak branching-change ceiling, a narrower distinction than the primary control. No claim is made about every possible solver or random draw.

## Audit and replay

The contract specifies spatial and cardiac endpoints, no spatial wrap, cyclic differences through the last bin, full acquisition access, sampling including both gradient endpoints, coordinate translation, column mapping, interpolation and units, inclusive bounds, tie treatment and unrounded aggregation. One miniature smoke fixture remains. The simulator prefix and all public files except CONTRACT.md retain their prior hashes. The only change to Role B tests is stricter constants.

Use the prescribed dev tag to build environment, then run ./recheck.sh and ./run.sh oracle with dev, fresh, stress or holdout as its second argument. Private logs under repair/ include reward, cgroup memory peak in bytes and full JSON. The two private seed variants fresh and holdout replace only acquisition and schedule seeds. Stress additionally replaces walk seeds. The frozen manifest covers solution, tests, contract, controls and seed variants. Native trial results are under repair/jobs/. The interim directory records the earlier ceiling experiment. Logs outside repair/ predate this repair.
