# Role A engineering report

## Scope and grounding

The benchmark isolates the acoustic alignment and pre-patch domain transfer in a pediatric screening research pipeline. The official code contains both operators, and Section VI of the accepted paper identifies that repository. See PROVENANCE.md for line references, exact citation, checked commit, data restrictions and the filter discrepancy. The problem is a deterministic extension of the signal pathway. It does not reproduce classification or estimate clinical accuracy. The additional ambient channel, contamination process and event-free style reference are engineering choices.

Each evaluation synthesizes 192 pairs on demand. The two devices capture independent same-site breath realizations. Unobserved 4 kHz lung flow, heart sound, drifting wheezes and damped crackles mix with burst-modulated friction, voiced harmonic interference, moving direct gain, signed delayed reflections, leakage, local contact noise and sensor floors. Both phone channels pass through 48 kHz acquisition. Each regime includes normal, wheeze, crackle and combined clips. No labels or latent waveform components are sent to the worker.

## Execution and coupling

The integrated worker must change both designated methods. The verifier compares parsed methods, checks fixed files and independently renders both maps with the hash-checked measurement code. The binary pipe carries only the input arrays and numeric predictions. The grader computes latent masks and all scores in its own process. This assumes the shared Harbor container and does not isolate malicious submissions.

1. The solution edits util/dataset.py, using broadband information, sparse delay identification, a banded smooth time-varying impulse-response fit, weighted feedback estimation and a bounded correction to avoid fitting away leaked breath. Its final subtractive estimate passes through Recording.align, the adapted acquisition code.
2. The worker builds three maps with the released repeat-and-fade and filterbank utilities. The second edit in models/ast_ftms.py estimates target moments. It uses a fixed seeded white-noise calibration of the actual bank, a respiratory envelope, line and transient rejection and shared variance estimates. Recovering the waveform must preserve these events. Transferring their energy would contaminate the source label.
3. Both candidate and ideal scope representations run the released block-zero source normalization, directional statistic blending and affine re-scaling before patch embedding. The phone row must remain identical. The resulting matrices determine both transfer errors. The four waveform errors also depend on the aligned physical reference. A standalone script cannot replace either stage.

## Calibration and holdout

The dev seed is 815390. Pilot work used 412703 and explored leakage stability. The loose-contact regime was revised to avoid near-singular mixing and retain independent excitation. A first stress run at 97821461 exposed a quiet-interval outlier. The final reference bounds the change in leakage during successive fits. The worst-regime wheeze and quiet guards were recalibrated. That stress seed is reported as a regression check. The next draw (3150988298) passed but had only 14.79% and 13.85% pooled headroom on crackle and offset. The corresponding limits changed from 0.0410 and 0.1040 to 0.0422 and 0.1075. This draw is also regression evidence. All reported margins use the final limits. The two regression log pairs were produced under the earlier tighter limits and are included for transparency. Locked denotes a complete rerun of dev with the final limits. Unseen denotes a new blind seed drawn after the last adjustment. All waveforms, event timings, gains, path realizations and noise draws regenerate. Only the master seed differs between the locked dev and unseen verifiers.

Blind seed 785873062.

Headroom is 100 × (ceiling − observed) / ceiling. Each cell shows the observed error and headroom. The six pooled objectives are binding. The same per-regime ceilings apply to every regime, and the table reports the largest observed mean for each. Percentages are computed from the logged eight decimal places.

| Check | Limit | Locked dev | Regression 1 | Regression 2 | Unseen |
|---|---:|---:|---:|---:|---:|
| pool Wheeze | 0.0650 | 0.05163945 (20.55%) | 0.05259748 (19.08%) | 0.05435209 (16.38%) | 0.05359779 (17.54%) |
| pool Crackle | 0.0422 | 0.03262157 (22.70%) | 0.03356738 (20.46%) | 0.03493507 (17.22%) | 0.03468509 (17.81%) |
| pool Loud | 0.0748 | 0.05954731 (20.39%) | 0.06211553 (16.96%) | 0.06191401 (17.23%) | 0.06217443 (16.88%) |
| pool Quiet | 0.0450 | 0.03647586 (18.94%) | 0.03801323 (15.53%) | 0.03617127 (19.62%) | 0.03718009 (17.38%) |
| pool Offset | 0.1075 | 0.08267626 (23.09%) | 0.08714604 (18.93%) | 0.08959140 (16.66%) | 0.08594494 (20.05%) |
| pool Modulation | 0.0760 | 0.06053161 (20.35%) | 0.05954578 (21.65%) | 0.05892938 (22.46%) | 0.06219289 (18.17%) |
| peak Wheeze | 0.1012 | 0.08582201 (15.20%) | 0.07675494 (24.16%) | 0.07484961 (26.04%) | 0.07157670 (29.27%) |
| peak Crackle | 0.0520 | 0.04131287 (20.55%) | 0.04067372 (21.78%) | 0.04309861 (17.12%) | 0.04165706 (19.89%) |
| peak Loud | 0.0910 | 0.07271715 (20.09%) | 0.07128912 (21.66%) | 0.07064476 (22.37%) | 0.07581794 (16.68%) |
| peak Quiet | 0.0650 | 0.05005318 (23.00%) | 0.05429220 (16.47%) | 0.04832585 (25.65%) | 0.04844398 (25.47%) |
| peak Offset | 0.1750 | 0.14050832 (19.71%) | 0.14479296 (17.26%) | 0.14005752 (19.97%) | 0.13562023 (22.50%) |
| peak Modulation | 0.0865 | 0.06827361 (21.07%) | 0.06720874 (22.30%) | 0.06507404 (24.77%) | 0.07005715 (19.01%) |

Worst-regime guards are distinct from pooled objectives. For example, unseen wheeze and quiet guard margins are 29.27% and 25.47% respectively. The same guards have 15.20% and 23.00% margin on dev. The wheeze cap binds most closely on dev. Tightening it enough to put the unseen guard below 28% would take dev below 15%. The six pooled error margins meet 15–24% independently on both locked dev and unseen. For each guard, the smaller of its two margins is also in the 15–24% range.

## Repeated Docker runs

The same reward, gain range and all 72 regime means and 12 aggregate values matched between each pair at the reported precision. Time includes the verifier startup and excludes image build and solution installation. Peak refers to cgroup memory. The 600 s timeout ratio uses the complete test script.

| Suite | Run | Reward | Gain range | Seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---|---:|---:|---:|
| locked | 1 | 1.0 | 0.94250–1.02684 | 74.124 | 8.09× | 719.4 |
| locked | 2 | 1.0 | 0.94250–1.02684 | 61.775 | 9.71× | 714.9 |
| stress | 1 | 1.0 | 0.78869–1.01725 | 86.909 | 6.90× | 715.4 |
| stress | 2 | 1.0 | 0.78869–1.01725 | 88.089 | 6.81× | 716.1 |
| blind | 1 | 1.0 | 0.94166–1.02562 | 82.734 | 7.25× | 717.8 |
| blind | 2 | 1.0 | 0.94166–1.02562 | 92.785 | 6.47× | 719.8 |
| unseen | 1 | 1.0 | 0.86862–1.02868 | 84.667 | 7.09× | 720.2 |
| unseen | 2 | 1.0 | 0.86862–1.02868 | 80.808 | 7.43× | 714.2 |

Discrete checks require two changed hooks, fixed measurement methods, valid shapes and bounds on all 192 responses, exact target identity in both renders, all gains in [0.70,1.30], six pooled passes and 72 regime passes. Every reference run satisfied all checks. There is no fractional allowance for failures.

## Controls

The standalone control runs its own acoustic cancellation and bank extraction on a probe. It leaves both required methods untouched. The static control uses one least-squares response over the entire aligned clip, followed by direct moments. The strong control uses broadband pre-emphasis, regularized multiscale local FIR fits with tapered windows and robust IRLS, quiet-window leak estimation, re-estimation after compensation, fixed-point reconstruction, and robust spectral outlier removal and smoothing. Both numerical controls complete all clips. Initial control development caught a resampling-axis issue and a negative-stride array. The table uses only corrected executions.

| Control | Reward | Pooled failures | Regimes failing ≥2 axes | Gain range |
|---|---:|---|---:|---|
| nop | 0.0 | rejected at integration | n/a | n/a |
| standalone_bypass | 0.0 | rejected at integration | n/a | n/a |
| decoupled_or_static | 0.0 | Wheeze, Crackle, Loud, Quiet, Offset, Modulation | 12 | 0.589702–1.079594 |
| strong_competent_baseline | 0.0 | Wheeze, Crackle, Loud, Quiet, Offset, Modulation | 12 | 0.943366–1.016170 |

| Control and split | Wheeze | Crackle | Loud | Quiet | Offset | Modulation |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static pool | 0.39884613 | 0.30872331 | 0.63267464 | 0.24572376 | 1.22534838 | 0.17982141 |
| decoupled_or_static peak | 0.56575951 | 0.43625013 | 0.82797075 | 0.45356362 | 1.54876104 | 0.23136988 |
| strong_competent_baseline pool | 0.14562662 | 0.11488644 | 0.22017479 | 0.06251884 | 0.59741701 | 0.18815264 |
| strong_competent_baseline peak | 0.20105142 | 0.15266443 | 0.27687294 | 0.09157939 | 0.79223941 | 0.23637737 |

| Regime | Strong control over ceiling |
|---|---|
| 0 Whisper | Crackle, Loud, Offset, Modulation |
| 1 Voiced interference | Wheeze, Crackle, Loud, Offset, Modulation |
| 2 Sliding contact | Wheeze, Crackle, Loud, Offset, Modulation |
| 3 Cavity echo | Wheeze, Crackle, Loud, Offset, Modulation |
| 4 Acoustic shunt | Wheeze, Crackle, Loud, Quiet, Offset, Modulation |
| 5 Muffled chest | Wheeze, Crackle, Loud, Offset, Modulation |
| 6 Self noise | Wheeze, Crackle, Loud, Offset, Modulation |
| 7 Voice with seal drift | Wheeze, Crackle, Loud, Quiet, Offset, Modulation |
| 8 Friction | Wheeze, Crackle, Loud, Offset, Modulation |
| 9 Tonal flutter | Wheeze, Crackle, Loud, Offset, Modulation |
| 10 Loose microphone | Wheeze, Crackle, Loud, Quiet, Offset, Modulation |
| 11 Combined shift | Wheeze, Crackle, Loud, Quiet, Offset, Modulation |

## Audit and reproduction

The public contract fixes sample origins, independent clocks, waveform gain and polarity, filter padding, resampling, frame ownership, padding and fade, moment denominators, band selection, mask equality, omitted denominators, averaging and comparison ties. One smoke exercises only the public interface. The task tree contains no upstream identity or host paths. See PUBLIC-HANDOFF.md for the public hashes. The installed Harbor 0.28.0 Task parser accepted the directory. No GPU or compose file is used.

The development image was built from environment with tag bmebench-a-bme-303-ieeejbhi-smartphone-based-detectio:dev. The private verify.sh takes a mode (dev, unseen, stress, blind or a control directory name) and a log stem. It uses the same two-CPU, two-thread environment, offline networking, auto-removal and a strict 3 GiB memory and swap cap. Each final_*.log contains the full corresponding run. The unseen directory holds the final verifier with only the seed changed. The stress and blind subdirectories preserve the earlier regression verifiers. The final_locked and final_unseen log prefixes identify the final evaluation. All code runs locally. These controls demonstrate discrimination against the named algorithms. No live frontier-model trial was performed.
