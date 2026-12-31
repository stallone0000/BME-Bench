# Role A engineering report

## Fit and boundaries

T11_BHI, neuro-signal. The offline target begins at the cached modality interface, an explicit deployment option discussed in the manuscript. The historical outcome clock, paired acquisition and clean central counterfactual are synthetic. They model instrument transfer and nonrandom missingness, with no patient record, vision checkpoint, hospital access or training dependency. The 16-channel descriptors and frozen head are compact surrogates. Scores measure engineering agreement with a reference service. They do not estimate actual survival accuracy or reproduce the reported clinical C-index.

The upstream numeric tokenizers, feature embedding, attention, multihead projections and multimodal gather, scatter and concatenation execute in the grader for central and restored inputs. An immutable SHA-256 check fixes the model. The upstream Cox loss in the editable survival module retains the event-weighted partial likelihood with a vectorized risk matrix. The reference uses it for historical calibration. An independent implementation in the verifier solves the central score equation grouped by time. See PROVENANCE.md for section and source details, licensing and changes.

## Coupling and controls

Each draw has 512 paired QC profiles, 1,024 historical patients and 1,536 evaluation patients. Latent burden, frailty and grade influence correlated descriptors and recording availability. A hidden acquisition phase shifts technical factors and changes localized failure frequencies. Scanner loadings, patient profiles, censoring and all local errors are resampled in each draw. The reference separates biology from paired nuisance variation, recovers observed coordinates by competing sparse and continuous robust fits, then calibrates on tied, right-censored outcomes. A separate numerical worker sees one modality per call. Only the grader holds audit references in its own memory. Full support preservation, bounded values, calibrated parameter ranges, finite monotone survival and integrity checks are mandatory. The grader measures opposing early and late error costs, historical comparable-pair disagreement and intervention fidelity in addition to transfer error. Three draws per regime give 36 panels and 92,160 patients per suite.

Regimes 00–11 stress archival coverage, outside planning scans, scarce tissue, digital referral, thin charts, reconstruction shift, stain shift, mixed referrals, focal extraction errors, short follow-up, advanced disease mix and earlier disease mix. See tests/cohort.py in the private evaluation package for exact distributions.

The initial single robust fit left too little separation from robust subspace recovery. The reference now uses predictive leverage to distinguish bad readings from large genuine responses. A preflight using seed 9205173 passed but exposed small margins on early errors and fluctuating raw ranking disagreement. Final thresholds use RMS sign disagreement and separate costs for early and late survival errors. The final independent runs below resample all random quantities and use the same limits as development. No stress seeds are shipped publicly.

## Final measured results

Headroom is 100 × (limit − error) / limit. Each metric must meet both locks. Values below are the eight decimals emitted by the verifier. Comparisons use full precision.

| Suite and lock | Transfer | Early | Late | Order | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled limit | 0.08300000 | 0.01945000 | 0.02245000 | 0.18300000 | 0.03630000 |
| Regime limit | 0.09300000 | 0.02700000 | 0.02845000 | 0.21500000 | 0.04780000 |
| dev mean | 0.06759033 | 0.01558282 | 0.01804539 | 0.14845993 | 0.02907837 |
| dev mean margin | 18.57% | 19.88% | 19.62% | 18.87% | 19.89% |
| dev max | 0.07513872 | 0.02113421 | 0.02249505 | 0.18032040 | 0.03807677 |
| dev max margin | 19.21% | 21.73% | 20.93% | 16.13% | 20.34% |
| unseen mean | 0.06734249 | 0.01581026 | 0.01836607 | 0.14633226 | 0.03010915 |
| unseen mean margin | 18.86% | 18.71% | 18.19% | 20.04% | 17.05% |
| unseen max | 0.07702060 | 0.02257035 | 0.02372147 | 0.16401536 | 0.03859468 |
| unseen max margin | 17.18% | 16.41% | 16.62% | 23.71% | 19.26% |

| Run | Reward | test.sh seconds | Cgroup peak bytes | Timeout ratio |
|---|---:|---:|---:|---:|
| dev 1 | 1.0 | 37.632 | 716865536 | 15.94× |
| dev 2 | 1.0 | 32.553 | 718880768 | 18.43× |
| unseen 1 | 1.0 | 38.118 | 714694656 | 15.74× |
| unseen 2 | 1.0 | 35.348 | 715022336 | 16.97× |

Every run used two CPU cores, two threads per configured math library, no network and a 3 GiB cgroup limit with swap disabled. No GPU allocation or VRAM. The upstream CPU path is sufficient despite the GPU seed hint. Development starts at 379421, independent stress at 71519761. The three replica seeds increment by one, each combined with regime index. Both repeats matched every reported regime and pooled value. Binary invariants require 100% compliance with no slack. The time and memory limits are resource guards.

## Negative controls

The standalone control supplies a separate pooled-risk and censor-calibration predictor, leaving the actual integration points untouched. Like nop it fails at the missing restore implementation. Static uses panel median offset correction. Adaptive ridge uses paired multivariate covariance and conditional innovation reweighting. The strongest control separates clean and nuisance modes with iteratively clipped residual SVD and solves mask-specific latent regression by 14 Huber IRLS iterations. All three integrated controls use the same full historical calibration as the reference.

| Control | Reward | Transfer | Early | Late | Order | Withdrawal | Regimes failing ≥2 caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | interface failure |
| standalone_bypass | 0.0 | — | — | — | — | — | interface failure |
| decoupled_or_static | 0.0 | 0.83068618 | 0.14408656 | 0.16975577 | 0.44903789 | 0.26864812 | 12 |
| adaptive_ridge | 0.0 | 0.19756957 | 0.04192295 | 0.04901018 | 0.24044932 | 0.08165473 | 12 |
| strong_competent_baseline | 0.0 | 0.09983327 | 0.02648799 | 0.03065951 | 0.19584100 | 0.04839161 | 9 |

Strong control by regime. Listed axes exceed the regime cap.

| Regime | Transfer | Early | Late | Order | Withdrawal | Failed |
|---|---:|---:|---:|---:|---:|---|
| 00 | 0.09012163 | 0.02436727 | 0.02872693 | 0.17667288 | 0.04849596 | Late, Withdrawal |
| 01 | 0.09814191 | 0.02290694 | 0.02805939 | 0.20390101 | 0.04664617 | Transfer |
| 02 | 0.09586612 | 0.01810755 | 0.02559078 | 0.18754625 | 0.04216884 | Transfer |
| 03 | 0.10938594 | 0.03606751 | 0.03848809 | 0.20937362 | 0.06260193 | Transfer, Early, Late, Withdrawal |
| 04 | 0.10354503 | 0.03150981 | 0.03453014 | 0.21440863 | 0.04666556 | Transfer, Early, Late |
| 05 | 0.08759060 | 0.02411706 | 0.02529069 | 0.17672715 | 0.04106176 | none |
| 06 | 0.10090358 | 0.02591688 | 0.02932314 | 0.18017507 | 0.04710565 | Transfer, Late |
| 07 | 0.09912065 | 0.02202017 | 0.02902142 | 0.19464110 | 0.04775837 | Transfer, Late |
| 08 | 0.11532757 | 0.03280654 | 0.03638671 | 0.22910979 | 0.05892517 | Transfer, Early, Late, Order, Withdrawal |
| 09 | 0.09859242 | 0.02271003 | 0.02899932 | 0.18691751 | 0.04232593 | Transfer, Late |
| 10 | 0.09837032 | 0.03063799 | 0.03111713 | 0.19937800 | 0.04836112 | Transfer, Early, Late, Withdrawal |
| 11 | 0.10103350 | 0.02668812 | 0.03238038 | 0.19124096 | 0.04858293 | Transfer, Late, Withdrawal |

## Integration and replay

The private probe checks bidirectional suppression, direct replay versus cached withdrawal, branch-context ablation and the independent tied-event solution. Recorded output follows.

```
Frozen model OK, calibration module unfinished
Interface OK
withdrawal replay 0 1.1102230246251565e-16
withdrawal replay 1 1.1102230246251565e-16
withdrawal replay 2 2.220446049250313e-16
bidirectional suppression 1499
mean index effect removing branch context 0 0.14411546805439532
mean index effect removing branch context 1 0.20818674727783676
mean index effect removing branch context 2 0.0673349608800557
tied event calibration 1.8506107757332302e-10 3.918498858723751e-11
```

The original and solved smoke fixture passed their expected checks. The Harbor task loader accepted the metadata. Full verification used the required manual Docker workflow. No frontier solver trial is claimed. Public hashes and anonymity review are in PUBLIC-HANDOFF.md. Private a-controls/run accepts oracle or a control name and a-controls/stress accepts the alternative starting seed. Rebuild the specified dev image first. The locked directory contains final logs. Earlier exploratory logs used provisional limits and do not represent final binary rewards.
