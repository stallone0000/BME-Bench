# Role A repair and verification

## Scope

The deployed path uses the paper’s 100 Hz supervised ECG backbone, frozen query readout and four-crop evaluation. See PROVENANCE.md for the paper and file mapping. This benchmark extends the regression protocol to acquisition shift. The recovery objective and simulated dipoles are task additions. Results describe signal fidelity on phantoms only.

Twelve regimes exercise sinus drift, ST shifts, ectopy, alternans, tachycardia, partial edge beats, tremor, line noise, electrode transients, rank loss, simultaneous gaps and combined faults. The supplied pipeline calls Compose, VectorTransform.estimate and TimeSeriesDataset.reconstruct on each record. A robust spatial fit supplies noisy source vectors. A smooth displacement basis competes with beat morphology and correlated local variation in a banded Gaussian fit. The dataset revisits electrode residuals with a phase-dependent prior. Projecting the returned cardiac vector through the subject's lead field preserves limb identities at missing cells.

The scorer checks six fixed files and two prefixes. A separate worker receives observations, calibration and triggers over a local socket. Clean signals and labels stay with the grader. The clean probe uses FixedCrop, four residual S4 blocks of state size 8 and width 24, LearnableQueryAttentionPool1d and TimeSeriesDataset.aggregate_predictions. In repair/regression.log, hooks show four [8,24,250] block inputs and one [8,250,24] query input for two records. The conjugate CPU kernel agrees with the independently evaluated rational expression within 1.59e−14. All 8,808 parameters are frozen. The existing weights were fit once on independent synthetic data, as recorded in train.log. The benchmark requires no training, downloaded checkpoint or GPU.

## Repair

* The oracle forms a contrast only when the nine-sample lookback exists and both weighted lead matrices provide reliable spatial information. Only those pairs contribute to the median. Unclassified beats retain the common morphology prior. Noise estimation likewise needs two reliable quiet samples.
* A rank-deficient or effectively singular observation contributes zero precision to the temporal fit. Its row and column are isolated with a unit diagonal and zero right-hand side. The original covariance then predicts at every time, including gaps. Surviving electrodes still enter the final dataset update. Cycle timing is bounded for very sparse trigger streams and empty basis support is skipped.
* Private regression tests cover all left-edge indices 0 through 8 with impulses at the opposite end, two partial beats at 0 and 999, all trigger peaks missing, a genuine inverted complex and erasures leaving 0, 1, 2 or 6 limb leads at the peak or lookback. Recovered unit peaks span 0.9977–0.9989 mV.
* R11[0] has a complete dropout at sample 255. Maximum lead error there is 0.04378 mV. In the installed R12[0], sample 280 has 11 measured leads. The fewer-than-three-lead gap is at 532–541, where maximum lead error is 0.01508 mV. The exact-trigger case is separately exercised above. Role B's reported original R11 and R12 regime gap means were 0.050914 and 0.030940 mV.

## Calibration and verification

Role B's generator, worker, integrity manifest, hard constraints and scoring logic are unchanged. Only the ten loss ceilings in tests/verifier.py changed alongside the public contract. The acceptance table was checked against the logged verifier values. Timing starts at zero, mask unions are inclusive and clipped, independent masks may overlap, and crops are disjoint and half open. No wraparound, alignment search or edge exclusions apply. Ties have identical scalar maxima. There is one public smoke record.

Calibration began with the installed seed 20261231 and pilots 3104200801 and 4321853791. In the first repair, all 101 checks passed twice on both dev and seed 89582162247968. That first holdout exposed only 11.55% worst drift margin and the strong control failed multiple axes in just two regimes. Those runs remain in repair/initial. Seed 89582162247968 then became calibration data.

The revised fit adds overlapping temporal contributions, uses stronger low-frequency regularization against drift leakage into morphology, accounts for RR dependence of repolarization and allows greater coherence within waves. The final electrode update trusts the denoised estimate more. Short matrix solves use one BLAS thread within a scoped limit. On the former holdout the worst drift dropped from 0.058729 to 0.039045. All ten final limits are tighter than the original public limits.

The next independent run used seed 82817853037433 and gave 17.46–23.10% margins across the ten comparisons. The worst complex error was 0.0099043 mV. To allow at least 18% on this calibration run, its ceiling changed from 0.0120 to 0.0122 mV. The other nine limits and both oracle modules stayed fixed. Both runs of this intermediate suite are in repair/preaudit. The seed became part of the calibration history.

The fresh seed 217632498029502 was derived after freezing the implementation and limits from the first 12 hexadecimal digits of SHA-256 of repair/freeze.sha256 plus 10¹². To quantify variation at fixed limits, a second independent replication used 157002745703858, derived with the next 12 hexadecimal digits and the same offset. Only the default master seed changes in the private Docker mount. The fixed forward/reverse determinism probe is shared. Each suite has 12 regimes of 96 independent records, with disjoint generation seeds across suites. Two consecutive runs per suite gave identical regime means, pooled and worst losses, maximum slew and maximum median residual.

Headroom is 100 × (1 − error / ceiling). All five axes use both pooled and worst-regime limits. Drift is dimensionless, other losses are in mV.

| Loss | Gate | Ceiling | Dev | Margin | Fresh | Margin | Replication | Margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Displacement | Pooled | 0.0049 | 0.0038841 | 20.73% | 0.0038736 | 20.95% | 0.0038648 | 21.13% |
| Displacement | Worst | 0.0071 | 0.0055855 | 21.33% | 0.0054342 | 23.46% | 0.0055117 | 22.37% |
| Complex | Pooled | 0.0094 | 0.0074855 | 20.37% | 0.0075521 | 19.66% | 0.0075108 | 20.10% |
| Complex | Worst | 0.0122 | 0.0095591 | 21.65% | 0.0097912 | 19.74% | 0.0097368 | 20.19% |
| Repolarization | Pooled | 0.0082 | 0.0064928 | 20.82% | 0.0065037 | 20.69% | 0.0064593 | 21.23% |
| Repolarization | Worst | 0.0126 | 0.0102474 | 18.67% | 0.0102299 | 18.81% | 0.0101995 | 19.05% |
| Gap | Pooled | 0.0073 | 0.0057081 | 21.81% | 0.0058845 | 19.39% | 0.0057828 | 20.78% |
| Gap | Worst | 0.0100 | 0.0078082 | 21.92% | 0.0082625 | 17.37% | 0.0081897 | 18.10% |
| Measurement drift | Pooled | 0.0340 | 0.0269890 | 20.62% | 0.0274654 | 19.22% | 0.0261723 | 23.02% |
| Measurement drift | Worst | 0.0491 | 0.0387581 | 21.06% | 0.0406123 | 17.29% | 0.0379500 | 22.71% |

All 30 comparisons across the three suites are within the 15–24% band. Dev spans 18.67–21.92%. Fresh spans 17.29–23.46%. Its worst gap and worst drift are below the narrower 18% target at 17.37% and 17.29%. Replication spans 18.10–23.02% with no further tuning. The results are empirical and do not guarantee a particular margin on every possible seed.

## Execution and hard constraints

The per-record hard constraints are validity checks outside the ten calibrated loss gates. All three suites passed all shape, finiteness, 8 mV magnitude, projection, mutation, integration, integrity, subprocess, stdout, thread and reverse-order checks. No record was dropped.

| Maximum over records | Cap | Dev | Margin | Fresh | Margin | Replication | Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Slew (mV/sample) | 0.0345 | 0.0166415 | 51.76% | 0.0187554 | 45.64% | 0.0187344 | 45.70% |
| Median residual (mV) | 0.063 | 0.0471376 | 25.18% | 0.0470007 | 25.40% | 0.0471349 | 25.18% |

| Docker run | Checks | Reward | Seconds | Timeout factor | Combined RSS (MiB) | Cgroup peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev-1 | 101/101 | 1.0 | 38.331 | 15.65× | 1250.12 | 454.97 |
| dev-2 | 101/101 | 1.0 | 36.666 | 16.36× | 1250.66 | 460.23 |
| fresh-1 | 101/101 | 1.0 | 41.685 | 14.39× | 1250.61 | 456.79 |
| fresh-2 | 101/101 | 1.0 | 40.514 | 14.81× | 1250.28 | 459.13 |
| replicate-1 | 101/101 | 1.0 | 35.668 | 16.82× | 1249.25 | 458.84 |
| replicate-2 | 101/101 | 1.0 | 39.578 | 15.16× | 1249.88 | 459.76 |

## Controls on the installed verifier

The untouched starter and external estimator both leave the two required method bodies missing. The verifier stops at the first unimplemented method. The static method uses ridge inversion and fixed high- and low-pass filters. The strong method uses graduated robust spatial regression, TP/PR interval selection, regularized cosine drift regression, a phase-matched prior with surviving-channel updates, impulse rejection, phase-adaptive smoothing and empirical beat shrinkage. It receives the same inputs as the reference and passes every per-record hard check. It fails two or more loss limits in 8 regimes. The status counts only these multi-axis failures.

| Control | Checks passed | Reward | Pooled failures | Worst failures | Regimes failing ≥2 axes |
| --- | ---: | ---: | ---: | ---: | ---: |
| nop | 9/10 | 0.0 | Stopped | Stopped | — |
| standalone_bypass | 9/10 | 0.0 | Stopped | Stopped | — |
| decoupled_or_static | 31/101 | 0.0 | 5/5 | 5/5 | 12/12 |
| strong_competent_baseline | 63/101 | 0.0 | 5/5 | 5/5 | 8/12 |

| Control and statistic | Displacement | Complex | Repolarization | Gap | Drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| decoupled_or_static pooled | 0.0510362 | 0.0630468 | 0.0606104 | 0.0741044 | 0.4244013 |
| decoupled_or_static worst_regime | 0.0590703 | 0.0768576 | 0.0667779 | 0.1494380 | 0.4750280 |
| strong_competent_baseline pooled | 0.0088029 | 0.0145896 | 0.0108317 | 0.0099475 | 0.0537692 |
| strong_competent_baseline worst_regime | 0.0147192 | 0.0230778 | 0.0185297 | 0.0160037 | 0.0941539 |

## Regime results

The final column lists the strong control’s failed worst-regime comparisons. All five reference values are shown for each suite.

| Regime | Suite | Displacement | Complex | Repolarization | Gap | Drift | Strong misses (dev) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R01_sinus_baseline_drift | Dev | 0.0037900 | 0.0068348 | 0.0058158 | 0.0047856 | 0.0236733 | displacement, complex |
| R01_sinus_baseline_drift | Fresh | 0.0037746 | 0.0068551 | 0.0057560 | 0.0050597 | 0.0266104 | — |
| R01_sinus_baseline_drift | Replication | 0.0038582 | 0.0068879 | 0.0057423 | 0.0049973 | 0.0235493 | — |
| R02_st_elevation_plateau | Dev | 0.0036754 | 0.0072618 | 0.0063100 | 0.0053381 | 0.0196152 | complex |
| R02_st_elevation_plateau | Fresh | 0.0036294 | 0.0072592 | 0.0062695 | 0.0050182 | 0.0190934 | — |
| R02_st_elevation_plateau | Replication | 0.0036189 | 0.0072629 | 0.0062599 | 0.0052952 | 0.0199356 | — |
| R03_broad_discordant_ectopic | Dev | 0.0036633 | 0.0077360 | 0.0065648 | 0.0056086 | 0.0283628 | displacement, complex, repolarization, gap, drift |
| R03_broad_discordant_ectopic | Fresh | 0.0037882 | 0.0078082 | 0.0067032 | 0.0057592 | 0.0286416 | — |
| R03_broad_discordant_ectopic | Replication | 0.0037819 | 0.0078476 | 0.0066180 | 0.0053632 | 0.0268744 | — |
| R04_t_wave_alternans | Dev | 0.0039382 | 0.0069971 | 0.0069849 | 0.0054839 | 0.0292101 | complex |
| R04_t_wave_alternans | Fresh | 0.0039215 | 0.0070210 | 0.0069418 | 0.0053513 | 0.0278650 | — |
| R04_t_wave_alternans | Replication | 0.0037844 | 0.0069219 | 0.0067288 | 0.0053344 | 0.0271780 | — |
| R05_tachycardia_overlap | Dev | 0.0039609 | 0.0067842 | 0.0057667 | 0.0062229 | 0.0247899 | displacement |
| R05_tachycardia_overlap | Fresh | 0.0040731 | 0.0067770 | 0.0057947 | 0.0063645 | 0.0262073 | — |
| R05_tachycardia_overlap | Replication | 0.0039429 | 0.0068547 | 0.0056934 | 0.0063404 | 0.0242376 | — |
| R06_bradycardia_edge_beats | Dev | 0.0035654 | 0.0070123 | 0.0059560 | 0.0041683 | 0.0279332 | displacement, complex, drift |
| R06_bradycardia_edge_beats | Fresh | 0.0037552 | 0.0070723 | 0.0062025 | 0.0042389 | 0.0309454 | — |
| R06_bradycardia_edge_beats | Replication | 0.0036716 | 0.0070490 | 0.0061965 | 0.0044014 | 0.0270535 | — |
| R07_muscle_tremor_bursts | Dev | 0.0034450 | 0.0079157 | 0.0057561 | 0.0050792 | 0.0233053 | displacement, complex, drift |
| R07_muscle_tremor_bursts | Fresh | 0.0033096 | 0.0079785 | 0.0056769 | 0.0051490 | 0.0271676 | — |
| R07_muscle_tremor_bursts | Replication | 0.0033308 | 0.0080147 | 0.0057463 | 0.0051108 | 0.0239496 | — |
| R08_line_interference_coherent | Dev | 0.0037804 | 0.0076817 | 0.0063633 | 0.0050399 | 0.0267802 | displacement, complex |
| R08_line_interference_coherent | Fresh | 0.0037890 | 0.0076331 | 0.0063685 | 0.0050001 | 0.0253435 | — |
| R08_line_interference_coherent | Replication | 0.0037580 | 0.0075515 | 0.0062993 | 0.0051164 | 0.0274751 | — |
| R09_electrode_transients | Dev | 0.0038683 | 0.0070137 | 0.0061221 | 0.0050623 | 0.0275656 | displacement |
| R09_electrode_transients | Fresh | 0.0037369 | 0.0073359 | 0.0060196 | 0.0063975 | 0.0259316 | — |
| R09_electrode_transients | Replication | 0.0037617 | 0.0071732 | 0.0060510 | 0.0051234 | 0.0270422 | — |
| R10_rank_deficient_precordial_drop | Dev | 0.0038510 | 0.0077439 | 0.0061583 | 0.0068831 | 0.0274132 | displacement, complex |
| R10_rank_deficient_precordial_drop | Fresh | 0.0038001 | 0.0077844 | 0.0061995 | 0.0070934 | 0.0262938 | — |
| R10_rank_deficient_precordial_drop | Replication | 0.0038264 | 0.0075522 | 0.0060569 | 0.0067468 | 0.0242762 | — |
| R11_simultaneous_multi_lead_gaps | Dev | 0.0034861 | 0.0072859 | 0.0058681 | 0.0070177 | 0.0264612 | displacement, complex |
| R11_simultaneous_multi_lead_gaps | Fresh | 0.0034717 | 0.0073096 | 0.0058824 | 0.0069201 | 0.0248726 | — |
| R11_simultaneous_multi_lead_gaps | Replication | 0.0035309 | 0.0072768 | 0.0059193 | 0.0073745 | 0.0245463 | — |
| R12_combined_multifault_stress | Dev | 0.0055855 | 0.0095591 | 0.0102474 | 0.0078082 | 0.0387581 | displacement, complex, repolarization, gap, drift |
| R12_combined_multifault_stress | Fresh | 0.0054342 | 0.0097912 | 0.0102299 | 0.0082625 | 0.0406123 | — |
| R12_combined_multifault_stress | Replication | 0.0055117 | 0.0097368 | 0.0101995 | 0.0081897 | 0.0379500 | — |

## Replay and release

From this authoring directory run `bash run.sh build`, then `bash run.sh checks dev regression`, `bash run.sh oracle dev dev-1`, `bash run.sh oracle fresh fresh-1` and `bash run.sh oracle pilot4 replicate-1`. Use suffix 2 for the second run. Run `bash run.sh CONTROL` with each table identifier. The script uses the specified ARM64 dev tag, offline execution, two CPU threads and 2800 MiB with swap disabled. The task retains the 600 s verifier, 3600 s agent and CPU-only Harbor configuration. These results come from Docker running tests/test.sh directly. Role B's historical Harbor report predates the repair.

The repair directory holds the logs, frozen hashes and seed. The older evidence directory and fresh.py refer to the superseded authoring harness. PUBLIC-HANDOFF.md covers all 13 public files. The full task scan checked 21 files. The generic scanner's two author-schema notices are expected for the required BME-Bench metadata. No identity, path, paper or source-location leak was found.
