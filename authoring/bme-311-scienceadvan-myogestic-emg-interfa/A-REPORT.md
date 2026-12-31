# Role A repair verification

## Evidence and task boundary

PROVENANCE.md maps the supplied manuscript to the pinned source. The task exercises the proportional control branch in a headless simulation. It makes no claim about patient outcomes. Calibration and live input enter through the big-endian packet decoder, the five biquad notch stages and the two-column circular spatial operator from Eq. (1). The pipeline retains 360 samples and computes the upstream channel RMS at each extraction. Session fits one controller per wearer and calls it once for every new frame. The upstream GaussianFilter produces the pose that the verifier reconstructs independently. A separate decoder has no input path.

Only the two allowed extension bodies are replaced by solve.sh. The additional 1,056 values describe signed covariance and broadband contact noise. The calibration fit uses neutral noise and isolated targets to estimate a variable number of spatial modes per digit. At prediction time the controller screens contacts, fits mixtures of translated fields, estimates a coherent nuisance direction, regularizes spatial demixing using prior activity and corrects cross-talk. It checks for implausibly concentrated activity within a digit. Adaptive smoothing and bounded trend compensation trade reaction speed against tremor. Interpolation from the feasible lower drive preserves slew and total drive. No live labels, regime information, seed, trial length or clock enter the estimator. A uniform change in recruitment remains partly confounded with intended amplitude.

## Review findings and repair

The prior placement penalties stopped increasing after one and one and a half rows. The revised score uses uncapped displacement and squared anchor distance. Acquisition is free across the full range. After four supported observations the tracker can move only half a row at a time. A local-only search in development got trapped following an involuntary burst. The final search still evaluates all hypotheses, checks the proposed fit and advances the actual decoder at the physical rate. This permits recovery from a slip that starts during silence.

The previous within-tick cubic projection suppressed the low end of the fatigued spectrum. A third-order 18 Hz Butterworth high-pass now uses the complete 360-sample window with constant left-end initialization. Only the last 72 samples contribute to the covariance. The filter is causal and the operator is independent of wearer data. Centering inverse gains in log space preserves the geometric scale before clipping. The permitted inverse range is now 1/1.55 through 1/0.55. Log updates are regularized toward unity to avoid chasing motor fluctuations.

The older 288 samples affect the last 72 through the three filter states. Factoring that block once avoids a large dense multiply per call. A Docker comparison against direct causal filtering on a random 32×360 input gave maximum absolute error 6.04e-14. The private response probe used sine and cosine pairs at every integer Hz and compared RMS transmission for 20–180 versus 30–390 Hz with equal power per frequency. Relative attenuation fell from 7.47% to 0.52%. This measures the additional feature stage only. See response.py and response.log.

A higher bounded trend contribution offsets filter and servo delay. There is no update to gain while placement is catching up with a distant proposal. Calibration also exposed an error after a direction reversal during near-silence. Weakening the position prior when confidence drops and accumulating spatial evidence over successive frames helps recover the correct territory. This change retains the physical speed limit.

In a compound test a coherent involuntary burst was sufficient to pull registration away from a valid placement. The controller now rejects placement and gain updates on near-rank-one activity when the calibrated mixture fit is weak. This also protects the slower anchor from the same nuisance.

## Evaluation protocol

All verification ran offline in fresh CPU-only Docker containers built from the authorized ARM64 base. Each manual run limited the cgroup to 3 GiB including swap, two CPUs and two threads for each specified library. No models or datasets were downloaded. The public smoke is the single silent interface check. The immutable acquisition, pipeline, notch implementation, extension prefixes and Gaussian filter are unchanged. The public contract clarifies the calibration clock, first live placement, stream reset and servo boundary. The verifier change is confined to synchronizing the published numerical limits and the contract digest. The generator, case list, safety checks, masks, aggregation and scoring logic are unchanged. The integrity probes share an interpreter with the implementation and do not isolate hostile Python.

The controller passed the unmodified Round 1 verifier for 20261231 and the same evaluator with master seeds 2002, 1001 and 3003. Those four cohorts informed development. The prior isolated slips on 20261231 and 2002 now yield dynamic closing error 0.04539 and static hold error 0.02716 respectively. Fatigue closing error fell from 0.06474 to 0.05080 on 20261231. The private probe checked both shift regimes on all four seeds and 20260311, 40 wearers in total. The maximum locked step was 0.5 rows within floating point precision. Wearer 1 stayed at −1.333 rows over ticks 407–419 and the peak pose deviation there was 0.15931. The probe also checked the gain bounds. See probe.py and probe.log.

The first independent draw, 665212825, passed twice with pooled margins 18.66–20.41%. At the initial recalibration its maximum hold and closing margins were 11.44% and 14.00%. This draw became calibration data for regime limits only. All pooled limits and the controller remained frozen. The second draw, 1939826768, also passed twice, with 20.32–21.40% pooled headroom. Its compound hold and closing errors were 0.05616 and 0.06078. With intermediate ceilings 0.0612 and 0.0695 this left 8.24% and 12.55%. Increasing demixer regularization traded a small hold improvement for slower closing. I retained the original repaired decoder. Both draws are included as calibration cohorts. Their results and hashes are in r2/interim and r2/validation.

The final regime hold and closing ceilings of 0.067 and 0.072 allow for variation in the four-wearer extremes. Relative to the original review these are increases of 3.08% and 5.88%. The pooled hold ceiling stayed at 0.0404. Every other ceiling was tightened. The reference cleared the original verifier before these changes.

The final files were hashed before drawing 2036831176. This holdout clears the 15–24% pooled band. Its hold and release margins are below the stricter 18% repair target. A further independent replication on 143748476 followed this observation with unchanged solution, thresholds and grading. Both draws are retained. Only the master seed differs from development in each draw. All results below are from complete runs. The repeated runs agreed exactly on all five pooled and 60 regime values, family counts and verdicts. The 665212825 repeat reproduced its original measurements. Both calibration draws are rescored below against the final limits. Relative paths for evidence start at r2/results. Use r2/run.sh with candidate, suite and a new output name. The frozen source hashes are in r2/freeze.sha256.

## Docker results

| Run | Checks | Reward | Seconds | Peak MiB | Timeout factor |
|---|---:|---:|---:|---:|---:|
| replication-1 | 27/27 | 1.0 | 19.571 | 279.4 | 30.66× |
| replication-2 | 27/27 | 1.0 | 28.609 | 272.5 | 20.97× |
| dev-1 | 27/27 | 1.0 | 36.889 | 274.4 | 16.27× |
| dev-2 | 27/27 | 1.0 | 33.364 | 269.0 | 17.98× |
| fresh-1 | 27/27 | 1.0 | 43.396 | 271.3 | 13.83× |
| fresh-2 | 27/27 | 1.0 | 30.577 | 271.6 | 19.62× |
| recheck-1 | 27/27 | 1.0 | 56.252 | 273.2 | 10.67× |
| recheck-2 | 27/27 | 1.0 | 47.125 | 270.2 | 12.73× |
| final-frozen | 27/27 | 1.0 | 25.176 | 269.2 | 23.83× |
| final-calibration | 27/27 | 1.0 | 24.903 | 263.7 | 24.09× |
| final-cal-1001 | 27/27 | 1.0 | 25.262 | 273.3 | 23.75× |
| final-cal-3003 | 27/27 | 1.0 | 26.484 | 272.2 | 22.66× |

The four final-prefixed runs above used the original contract and verifier with development seeds 20261231, 2002, 1001 and 3003 respectively. The recheck rows used 665212825 under intermediate limits. The dev, fresh and replication rows use the final release. Peak memory comes from the container cgroup. The timeout is 600 seconds.

Native Harbor 0.28.0 oracle scored 1.0 with 27/27 checks in 41.423 verifier seconds.

Native Harbor 0.28.0 nop scored 0.0 with 11/27 checks in 12.010 verifier seconds.

## Continuous and discrete checks

Headroom is 100 × (1 − score / limit). Each regime row uses the largest of its 12 scores. The tighter motion row uses the second largest. A larger headroom in an individual cohort indicates that another cohort may bind that guard more closely. Cal 1 and Cal 2 are 665212825 and 1939826768 respectively.

| Axis | Limit | Dev | Margin | Cal 1 | Margin | Cal 2 | Margin | Holdout | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_hold_error | 0.0404 | 0.0320180 | 20.75% | 0.0321554 | 20.41% | 0.0318671 | 21.12% | 0.0335763 | 16.89% |
| pooled_open_fine | 0.0244 | 0.0189503 | 22.33% | 0.0198463 | 18.66% | 0.0192428 | 21.14% | 0.0194804 | 20.16% |
| pooled_closing_error | 0.0575 | 0.0451910 | 21.41% | 0.0466040 | 18.95% | 0.0452573 | 21.29% | 0.0455556 | 20.77% |
| pooled_release_error | 0.0675 | 0.0536891 | 20.46% | 0.0540173 | 19.97% | 0.0537856 | 20.32% | 0.0554972 | 17.78% |
| pooled_hold_motion | 0.0172 | 0.0134044 | 22.07% | 0.0139618 | 18.83% | 0.0135188 | 21.40% | 0.0135261 | 21.36% |
| regime_hold_error | 0.067 | 0.0441058 | 34.17% | 0.0513661 | 23.33% | 0.0561560 | 16.19% | 0.0466318 | 30.40% |
| regime_open_fine | 0.0306 | 0.0229691 | 24.94% | 0.0255685 | 16.44% | 0.0246663 | 19.39% | 0.0238538 | 22.05% |
| regime_closing_error | 0.072 | 0.0516742 | 28.23% | 0.0584803 | 18.78% | 0.0607758 | 15.59% | 0.0522338 | 27.45% |
| regime_release_error | 0.079 | 0.0628825 | 20.40% | 0.0600549 | 23.98% | 0.0627444 | 20.58% | 0.0653375 | 17.29% |
| regime_hold_motion | 0.0225 | 0.0174331 | 22.52% | 0.0171678 | 23.70% | 0.0185187 | 17.69% | 0.0169410 | 24.71% |
| tight_hold_motion | 0.0205 | 0.0159913 | 21.99% | 0.0167430 | 18.33% | 0.0144869 | 29.33% | 0.0150694 | 26.49% |

### Additional independent replication

Both runs on the replication seed cleared 18–24% on all five pooled axes. The combined column is descriptive. It pools squared errors over 96 independent wearers, counting each wearer only once. The two draws each received independent binary verdicts. The denominators in denominators.json reproduce the exact observation weights from the target generators. These values do not affect grading.

| Axis | Replication score | Replication margin | Two-draw pooled margin |
|---|---:|---:|---:|
| pooled_hold_error | 0.0315148 | 21.99% | 19.40% |
| pooled_open_fine | 0.0193122 | 20.85% | 20.51% |
| pooled_closing_error | 0.0451569 | 21.47% | 21.12% |
| pooled_release_error | 0.0537080 | 20.43% | 19.10% |
| pooled_hold_motion | 0.0134650 | 21.72% | 21.54% |
| regime_hold_error | 0.0428490 | 36.05% | — |
| regime_open_fine | 0.0245447 | 19.79% | — |
| regime_closing_error | 0.0539393 | 25.08% | — |
| regime_release_error | 0.0627546 | 20.56% | — |
| regime_hold_motion | 0.0156419 | 30.48% | — |
| tight_hold_motion | 0.0151633 | 26.03% | — |

Per-regime margins vary more than pooled margins. The hold guard leaves over 28% on development and both individual holdouts. The compound cohort in Cal 2 requires the tighter end of that range. The 15–24% claim applies to the five pooled axes and to the worst observed error for each guard across cohorts. It does not hold for every guard on every individual draw.

### Observed variation across cohorts

The next table gives the largest measured error for each lock over all eight cohorts with identical controller files. It includes development and calibration and does not estimate population guarantees. An individual cohort can leave more room on a regime guard when another cohort sets its observed maximum.

| Lock | Highest score | Margin |
|---|---:|---:|
| pooled_hold_error | 0.0335763 | 16.89% |
| pooled_open_fine | 0.0199767 | 18.13% |
| pooled_closing_error | 0.0466040 | 18.95% |
| pooled_release_error | 0.0554972 | 17.78% |
| pooled_hold_motion | 0.0140676 | 18.21% |
| regime_hold_error | 0.0561560 | 16.19% |
| regime_open_fine | 0.0255685 | 16.44% |
| regime_closing_error | 0.0607758 | 15.59% |
| regime_release_error | 0.0653375 | 17.29% |
| regime_hold_motion | 0.0185187 | 17.69% |
| tight_hold_motion | 0.0171330 | 16.42% |

| Suite | Tight motion ≥11 | Live ticks | Drive and servo violations | Prefix difference |
|---|---:|---:|---:|---:|
| Development | 12/12 | 25760 | 0 | 0.0 |
| Cal 1 | 12/12 | 25760 | 0 | 0.0 |
| Cal 2 | 12/12 | 25760 | 0 | 0.0 |
| Holdout | 12/12 | 25760 | 0 | 0.0 |
| Replication | 12/12 | 25760 | 0 | 0.0 |

All six families passed. This includes the protected file digests, imports and immutability, exact feature repeatability, short arbitrary records, wearer isolation, silence and rail inputs, memory and actuator checks. The binary verdict has no partial credit.

The five values per row below are hold error, open/fine, closing error, release error and hold motion, in that order.

| Regime | Development | Holdout |
|---|---|---|
| r01_baseline_simultaneous | 0.024572 / 0.017390 / 0.039558 / 0.052648 / 0.011673 | 0.026718 / 0.017735 / 0.044636 / 0.052701 / 0.012374 |
| r02_fast_transitions_fine | 0.023876 / 0.017508 / 0.043406 / 0.050732 / 0.011696 | 0.024904 / 0.016234 / 0.039293 / 0.051949 / 0.012725 |
| r03_shift_static | 0.028918 / 0.016873 / 0.043318 / 0.049347 / 0.012722 | 0.028730 / 0.019475 / 0.043371 / 0.055039 / 0.012907 |
| r04_shift_dynamic | 0.024791 / 0.018298 / 0.045394 / 0.053247 / 0.012930 | 0.029669 / 0.017285 / 0.042156 / 0.053993 / 0.012486 |
| r05_motion_transients | 0.027500 / 0.017948 / 0.044537 / 0.052527 / 0.012322 | 0.026610 / 0.018624 / 0.043142 / 0.050393 / 0.013268 |
| r06_poor_contact | 0.025713 / 0.017292 / 0.042300 / 0.048505 / 0.012453 | 0.030178 / 0.017198 / 0.042052 / 0.053205 / 0.013465 |
| r07_line_pickup | 0.024772 / 0.016122 / 0.038696 / 0.053181 / 0.012291 | 0.028701 / 0.018704 / 0.046090 / 0.054578 / 0.014530 |
| r08_fatigue_spectral | 0.038052 / 0.019263 / 0.050795 / 0.053574 / 0.014685 | 0.041689 / 0.019494 / 0.050378 / 0.055435 / 0.015069 |
| r09_electrode_gain_drift | 0.043326 / 0.020847 / 0.042322 / 0.062883 / 0.012829 | 0.043233 / 0.023854 / 0.045913 / 0.057037 / 0.012610 |
| r10_elevated_noise | 0.024035 / 0.019983 / 0.045063 / 0.051613 / 0.011448 | 0.030890 / 0.019095 / 0.048845 / 0.052240 / 0.009958 |
| r11_involuntary_activity | 0.039195 / 0.020648 / 0.049039 / 0.054013 / 0.017433 | 0.030760 / 0.023314 / 0.042635 / 0.059012 / 0.013838 |
| r12_compound_clinical | 0.044106 / 0.022969 / 0.051674 / 0.058497 / 0.015991 | 0.046632 / 0.021530 / 0.052234 / 0.065338 / 0.016941 |

## Mechanical controls

The starter returns zero. The standalone packet regression has no registered callback and receives no live frames. The static control fits a two-window ridge model with a feasible drive update. The strong baseline estimates power templates and five circular placements, uses iteratively reweighted nonnegative fits with projected refinement, then smooths and enforces the actuator limits. The independent baseline deblurs spatially and uses high-pass power, online noise adaptation, outlier weighting, nonnegative least squares, adaptive smoothing and damped inverse servo compensation.

| Control | Reward | Passed | Pooled scores | Regimes failed | ≥2 axes failed | Seconds |
|---|---:|---:|---|---:|---:|---:|
| nop | 0.0 | 11/27 | 0.664031 / 0.113019 / 0.445260 / 0.392083 / 0.000000 | 12 | 12 | 15.889 |
| standalone_bypass | 0.0 | 11/27 | 0.664031 / 0.113019 / 0.445260 / 0.392083 / 0.000000 | 12 | 12 | 16.644 |
| decoupled_or_static | 0.0 | 9/27 | 0.256434 / 0.140702 / 0.210411 / 0.175531 / 0.036113 | 12 | 12 | 23.020 |
| strong_competent_baseline | 0.0 | 9/27 | 0.089268 / 0.099343 / 0.127628 / 0.114172 / 0.032596 | 12 | 12 | 26.552 |
| independent_baseline | 0.0 | 9/27 | 0.107109 / 0.108223 / 0.114037 / 0.104185 / 0.039891 | 12 | 12 | 48.563 |

Both classical baselines completed the safety checks. Neither passed the performance requirements. All five controls passed the public interface smoke. No frontier-agent trial was performed. The manifest covers every file in the image context, instruction and task metadata. No paper or repository identifiers, personal names, host or storage paths or mirror URLs were detected.
