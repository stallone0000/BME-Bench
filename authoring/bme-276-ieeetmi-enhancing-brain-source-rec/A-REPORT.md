# Role A verification for Round 2

**ready_for_b** · `bme-276-ieeetmi-enhancing-brain-source-rec` · T07_NRE · neuro-signal · CPU linux/arm64

## Research task and upstream integration

Recover the signed evoked map from every trial. A structured second current now passes through the same conductivity-dependent lead field. Its hidden support changes by train. Twenty of 32 trials per train carry this signed interference, with a scalp standard deviation 1.1–1.9 times that of the target. Projecting out a train's largest mode can erase target activity. Retaining it can produce a well-localized map of the wrong source. The reconnection changes gain and cable pattern. Faults, pickup, reference and independent noise also vary across interleaved acquisition regimes. Each regime has 480 quiet and 800 burst trials across the eight sessions. The solver returns exactly one tensor. No labels, training stage, calibration targets or separate subtask are supplied.

`PROVENANCE.md` maps the paper to the pinned checkout and the retained inverse, grid operators and attention. Re-extraction matched the two pairs of real BEM fields, xyz coordinates and lattice indices exactly. The controlled superposition and recording stresses are simulated. Clinical claims are outside scope. The original seven-file public surface, immutable prefixes, five-row smoke check and two-CPU environment remain. Session generation and scoring stay private. The earlier B and C reviews cover Round 1 only. The current verifier adapts the previous independent harness for Role A testing. Role B still needs to verify this round independently.

The private analytic check verified all 160 train partitions and both conditional masks. Reversing every current yielded zero magnitude transport and peak error with relative current and field errors of two. Stress-specific amplitude rescalings gave the expected conditional and pooled errors. Zero and excessive norms were rejected. The public file audit checked timestamps, archive extras and all seven public hashes.

## Discrimination

`r2/replay.py` reconstructs the submitted modules from the six editing commands in the archived solver rollout. It excludes auxiliary shell checks and the scratch test edit. The files are preserved under `a-controls/r1_winner/`. The archived first session produced identical floating point values for all five errors and both norm extrema in the positive replay. Only that session plus its repeat were supplied to the old eight-session harness, so the positive comparison uses the session values. The old harness cannot award a full-suite pass with seven sessions absent.

The old method recovers the measurements, adapts gains and pickup, and assigns one patch per row. That cannot explain an additional intermittent cortical source. Its full Round 2 run passes static, runtime pipeline, physical and resource checks. The PCA control retains the oracle's calibration, robust six-column fits, fault weights, background gating and uncertainty pooling. It re-estimates the background by train-wise robust PCA each iteration. The static control fits a global sensor calibration and spatial mixture. The bypass control moves the complete reconstruction into the spatial stage, handing it unchanged copies in a dictionary. The no-op leaves both files untouched.

| Control | Reward | Checks passed | Worker s | Current | Quiet | Transport mm | Peak | Burst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 14/34 | 175.502 | 1.01763 | 0.106643 | 17.2724 | 0.412039 | 1.41662 |
| strong_competent_baseline | 0.0 | 14/34 | 56.21 | 0.567318 | 0.131894 | 6.0656 | 0.351904 | 0.385664 |
| decoupled_or_static | 0.0 | 9/34 | 67.031 | 1.54055 | 0.616939 | 22.5386 | 0.689741 | 1.53968 |
| standalone_bypass | 0.0 | 3/34 | 46.276 | — | — | — | — | — |
| nop | 0.0 | 1/34 | 0.0 | — | — | — | — | — |

Failed ceilings out of five for each complete scientific control follow. The bypass fails the feature contract and the starter fails the static gate.

| Control | Reference | Pickup | Contact | Noise | Pooled |
|---|---:|---:|---:|---:|---:|
| r1_winner | 4 | 4 | 4 | 4 | 4 |
| strong_competent_baseline | 4 | 4 | 4 | 4 | 4 |
| decoupled_or_static | 5 | 5 | 5 | 5 | 5 |

## Inference and acceptance

Conditioning recovers voltage coordinates of the physical inverse, computes masked spatial patch responses under both fields and factors the noise profile. The spatial stage infers the boundary and initializes cable and background loadings. A projected search and robust local fits separate private currents, reference, cable and train-specific activity. Residuals projected off local fits update the train mode and calibration. The train loading shrinks toward a physical patch. Demixed strength informs the burst decision. Spatial attention pools the remaining location and width hypotheses. Each solve uses session inputs only.

The 25 inclusive numerical locks use direct unrounded errors. Each pooled ceiling is strictly below the mean regime ceiling for that metric. Cells show development error / validation error / ceiling followed by both margins in percent. Margin is 100 × (1 − error / ceiling).

| Scope | Current | Quiet | Transport mm | Peak | Burst |
|---|---:|---:|---:|---:|---:|
| Reference | 0.36808 / 0.35288 / 0.44636 (17.54%, 20.94%) | 0.095151 / 0.087906 / 0.1126 (15.50%, 21.93%) | 3.5103 / 3.3327 / 4.2706 (17.80%, 21.96%) | 0.30567 / 0.29981 / 0.37367 (18.20%, 19.76%) | 0.15545 / 0.15985 / 0.19316 (19.52%, 17.25%) |
| Pickup | 0.3738 / 0.37178 / 0.46162 (19.03%, 19.46%) | 0.096202 / 0.094127 / 0.11541 (16.64%, 18.44%) | 3.5438 / 3.5369 / 4.4408 (20.20%, 20.36%) | 0.31322 / 0.30627 / 0.3748 (16.43%, 18.28%) | 0.15827 / 0.16864 / 0.2019 (21.61%, 16.47%) |
| Contact | 0.38763 / 0.36963 / 0.4684 (17.24%, 21.09%) | 0.094586 / 0.087794 / 0.11318 (16.43%, 22.43%) | 3.7447 / 3.5713 / 4.5474 (17.65%, 21.47%) | 0.31178 / 0.30443 / 0.37806 (17.53%, 19.48%) | 0.16886 / 0.15957 / 0.2079 (18.78%, 23.25%) |
| Noise | 0.43112 / 0.41447 / 0.53201 (18.96%, 22.09%) | 0.11833 / 0.11524 / 0.14657 (19.26%, 21.37%) | 4.3517 / 4.1489 / 5.4005 (19.42%, 23.18%) | 0.30393 / 0.29701 / 0.38378 (20.81%, 22.61%) | 0.1843 / 0.18587 / 0.23053 (20.05%, 19.37%) |
| Pooled | 0.39016 / 0.37719 / 0.47298 (17.51%, 20.25%) | 0.10107 / 0.096267 / 0.12089 (16.40%, 20.37%) | 3.7876 / 3.6474 / 4.6246 (18.10%, 21.13%) | 0.30865 / 0.30188 / 0.37432 (17.54%, 19.35%) | 0.16672 / 0.16848 / 0.20657 (19.29%, 18.44%) |

## Reproducibility

The development master is 39164072. Validation master 206283246 was generated after the freeze. Only the master seed differs. This was the seventh blind draw under the balanced design. The six earlier draws all passed and entered calibration because one or more margins were outside the requested range. One trial reached 29.298% slack under an earlier ceiling. The reported interval describes the final pair of seeds. See `CALIBRATION.md` for all trials and `r2/v7/sensitivity.json` for retrospective checks. Every oracle run passed 34/34, with identical session metrics across cold repeats of each seed and zero maximum absolute component change for the in-process repeat. Headroom spans **15.497% to 23.248%**. The minimum runtime factor is **9.62×**, using the tighter of worker and grader ratios. These measurements apply to the tested seeds on the shared host.

| Run | Reward | Worker s / 510 | Grader s / 560 | Factor | Combined MiB / 3072 |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 53.001 | 54.635 | 9.62× | 1510.3 |
| dev2 | 1.0 | 45.491 | 47.186 | 11.21× | 1539.14 |
| validation1 | 1.0 | 50.443 | 52.196 | 10.11× | 1527.46 |
| validation2 | 1.0 | 49.786 | 50.975 | 10.24× | 1502.89 |

The tagged image `bmebench-a-bme-276-ieeetmi-enhancing-brain-source-rec:r2` used linux/arm64. Manual runs used automatic removal, isolated networking, two CPUs, four GiB and two-thread limits for OpenBLAS, OpenMP, MKL and PyTorch.

The private `r2/v7/` directory contains source hashes, a seed-only validation copy, submission hashes, Docker results and `evidence.json`. Run `python3 r2/evidence.py v7` from the authoring directory to recompute the decisions from those receipts. See `r2/README.md` for Docker reproduction and `PUBLIC-HANDOFF.md` for the public file inventory.
