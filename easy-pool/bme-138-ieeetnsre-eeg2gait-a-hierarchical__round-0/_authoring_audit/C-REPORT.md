# Role C independent audit · 30 December 2026

**ready_for_luna · 96/100 · zero defects**  
Task `bme-138-ieeetnsre-eeg2gait-a-hierarchical` · T07_NRE · neuro-signal

The repaired verifier clears the prior rejection. The judge no longer applies a 565-second cutoff. The shell fallback now sends SIGINT after 600 seconds with three seconds for cleanup. Harbor and the contract both budget 600 seconds for the entire suite. No timing microbenchmark affects quality scores.

## 1. Full text and official source

- The seed year is 2025. Both links resolve locally. The text contains 79,774 characters and pdfinfo parsed a 16-page PDF 1.7 with matching title and authors. The 2026 revision is also within scope.
- Page 1 names the [authors’ repository](https://github.com/FuXi1999/EEG2GAIT). Its README directs updates to the [seed repository](https://github.com/NgHanWei/EEG2Gait). The clean checkout has that origin and HEAD `f07fce0550c4f69e18fd0138fac91e6a89a00372`, exactly as pinned.
- PROVENANCE.md maps III.A–D, Fig. 1 and equations 1–5 to temporal padding, spatial adjacency and graph propagation in models/GaitGraph_model.py and sbj_dep_train.py. III.E–H connects the spatial stage to models/DCN_model.py. III.I equations 8–12 map to utils/FreDF.py. I regenerated graph.py and trajectory.py from the checkout with vendor.py in a temporary directory. Both matched the public and verifier copies byte for byte.
- The trusted parent encodes the restored field through temporal convolution, two normalized graph branches, residual fusion and grouped spatial filtering. The preserved time and frequency loss directly affects reward. The phantom, calibration and inverse decoder are benchmark extensions. This is synthetic walking replay without human-subject validation.

## 2. Engineering and anonymity

- The 59-channel, 100 Hz signal model includes cap translation, lead-field derivatives, correlated nuisance signals, variable noise, contact faults and gaps. The solver must infer bilateral phase and excursion, restore the field and recover six synchronized joint trajectories. The contract provides a forward model and assessment rules while leaving robust estimation and graph inversion open. This is a nonlinear signal inverse problem with hidden physical targets.
- Docker inspection confirmed arm64 and an empty User field for bmebench-base-neuro-signal:arm64. The Dockerfile retains root. The packaged workload uses two CPUs and zero GPUs, so no GPU Compose file is needed. Fixed seeds, calibrated weights, single-thread math settings and local inputs support deterministic offline execution. The oracle installs only its two method bodies and reads no tests.
- The container allocation is 4096 MiB. The submission budget is 3 GiB, monitored via worker high-water RSS and cgroup anonymous growth. Sequential oracle peaks were 579,288 and 598,212 KiB with no VRAM. Sampling gives evidence of usage, not a hard whole-container 3 GiB cap.
- All seven public handoff hashes and six frozen verifier hashes matched. Manual inspection and searches found no publication identifiers, authors, venue or source links in the instructions or environment. No root README exists. All 16 task files were clean for the specified local identities, paths, groups, hosts and mirrors. task.toml names BME-Bench and contains no verifier environment table.

## 3. Native receipts and controls

I read both current jobs under synth/b-verify-jobs using the task ID plus the suffixes below. Both lock.json files record Harbor 0.28.0. Each Docker job completed one trial with zero errors. Both trial result.json files have null exception_info and checksum `675365390bcec549e4175b9da2051f2f22a47354fcb570bce26e8d5782681e5b`. Each verifier/reward.txt agrees with its trial reward. No Harbor rerun was necessary.

| Job or saved control | Pass / 64 | Failed regimes | Reward |
|---|---:|---:|---:|
| -oracle · zjmRELv | 64 | 0 | 1.0 |
| -nop · 926DyYP | 51 | 12 | 0.0 |
| standalone-bypass | 45 | 12 | 0.0 |
| strong-competent-baseline | 58 | 5 | 0.0 |
| demodulated variant | 60 | 3 | 0.0 |

Each results.json covers integrity, both stages, 48 bouts, 12 regimes and pooled grading. I recomputed the five means per regime and pooled means from the saved cases for all five runs and checked decisions against the public ceilings. The minimum oracle margin across 65 continuous scores is 63.61% for pooled waveform error, 1.299082 against 3.57.

The strong control alternates robust noise-weighted fits and displacement updates, smooths estimates, reconciles harmonics and iterates graph inversion. It fails asymmetry, contacts, sector loss, heteroscedastic noise and mixed faults. Removing inversion increases pooled angle MAE from 0.279 to 1.791 degrees. Even the demodulated variant fails sector loss, heteroscedastic noise and mixed faults. The progress history shows initial authoring followed by verifier repair. No previous winning round applies.

## 4. Contract and ground truth

1. **Acquisition and atlas.** tests/bouts.py centers lead and gradient maps over all 59 sites before dropout. Translation acts on the observations only. The scored field uses nominal lead. The generator orders left then right, pairs cosine before sine and scales only the four nonconstant atlas harmonics. The worker validates finite float64 arrays and preserves input bytes. The judge splits each bout after 13,200 coefficient values before reshaping displacement.
2. **Velocity and bounds.** tests/judge.py takes 1,099 successive differences at 100 Hz without wrapping, then computes RMS velocity error. Componentwise absolute maxima use inclusive limits. Oracle maxima were 1.233214/1.6, 4.15/5 mm, 66.179724/95° and 635.808721/700°/s. The last has 9.17% clearance as a hard sample invariant. All continuous scoring metrics exceed the requested 15% margin.
3. **Waveform and aggregation.** The judge transposes to joint-by-time float32. Trajectory uses the full unnormalized last-axis FFT, mean complex modulus, the documented log adjustment and equal weighting with adjusted MSE. It subtracts the perfect-target loss in float32. All rows count. Regime and pooled ceilings are inclusive and independently mandatory.

The score reflects strong source fidelity and complete behavioral evidence. Residual limits are the synthetic scope and sampled memory accounting. Neither changes the published scoring requirements.
