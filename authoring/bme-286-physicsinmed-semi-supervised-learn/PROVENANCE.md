# Private source ledger

Jing Zhang, Alexandre Bousse, Chi-Hieu Pham, Kuangyu Shi and Julien Bert. “Semi-supervised learning for dose prediction in targeted radionuclide therapy: a synthetic data study.” Physics in Medicine & Biology 71(2), 025005 (2026). DOI 10.1088/1361-6560/ae36df. Read the linked full text of https://arxiv.org/pdf/2503.05367.pdf (v2, 12 September 2025, title omits “Therapy”). The section numbering below follows that text.

Official https://github.com/jizhang02/semidose at 98a34c294e0c2287a9352b3a0c3b485cc3c8db6c verified with git rev-parse. Read-only symlinks point to the prefetched originals. Full MIT notice in UPSTREAM-LICENSE accompanies this authoring bundle. Keep with source distributions. Only small functional excerpts are used in the anonymized port.

| Paper | Official source | Task correspondence |
|---|---|---|
| III.A Fig 1–2 and (1), III.B Fig 3 and (2)–(3) | src/train_regfixmatch.py lines 56–102, src/hyper_parameter.py | training.py retains the stacked weak predictions, per-subject dispersion selection, detached mean and L1 consistency plus supervised and strong-view losses. Correct the original view-major chunking and no-grad scope. Use relative dispersion and compact deterministic regression in log dose. |
| III.C Fig 4–5, Table I, (4)–(5) | src/data_load.py Dose_Data.__getitem__ and data_split_crossval consume the generated images and labels. No generator is released. | verifier_core.py replaces unavailable XCAT, projection reconstruction and GATE with column lengths, count-space detector response, compartment kinetics and local energy deposition. No claimed reproduction of MC. |
| III.D.1 Fig 6, III.D.2 (6), Table II | src/data_load.py lines 125–203, src/model_load.py lines 157–178, src/train_regfixmatch.py lines 32–50 | data_load.py, model_load.py and training.py adapt the three-channel organ interface, weak list and strong pair, encoding and scalar linear head. Preserve count scale, use repeated acquisitions instead of photo transforms and replace the pretrained backbone. |
| III.D.3 (7)–(9), III.E, IV.A–C Tables III–V and Fig 9–11 | src/train_regfixmatch.py validation and test loops, src/hyper_parameter.py metric definitions | Percentage errors with organ stratification, adverse tails, relative cross-organ response and repeatability replace fold ranking and correlations. Synthetic OARs only, matched tracer target, no tumors, no clinical prescription or human data. |

## Port audit

The reusable portions of the official scripts are embedded within their main loop. The port isolates those fragments in a callable trainer. Counting line numbers from one, the original train_regfixmatch.py lines 64, 70, 83, 88, 73, 61, 66, 77 and 98–100 correspond directly to training.py lines 34, 35, 42, 46, 52, 58, 59, 62 and 64–66. Lines 40–51 and 63 implement corrected vectorization of the original 81–96. The original 84 chunks view-major data by nominal batch size. The port reconstitutes each subject's predictions along the view axis. The original 79–96 also detaches the error computation. Only teacher targets are frozen here. The six-way parameter matrix replaces the original backbone and final scalar layer. No pretrained weights, optimizer checkpoints, or plots are used. The supervised-only counterfactual in a-controls/teacher_only.py removes the transferred refinement for the ablation in A-REPORT.md.

The quantitative loader retains the source class interface and channel construction from data_load.py 158–172. Its batch execution accesses native-scale arrays directly to avoid six duplicate PET and CT copies. The public model_load.py is an editable encoder interface derived from the upstream forward role. The official training loop is the critical source reuse. Kinetics, motion simulation, inverse estimator, score definitions, fixtures and harness were authored for this task.

## Round 1 scope

The same pinned upstream source underlies the loader and training path. The simulator and grader extend the independent Round 0 verifier. The 4 × 4 detector electronics, acquisition-specific efficiency drift, intermittent live fraction loss, robust inverse calibration, asymmetric quartile loss and operating limits are benchmark extensions. They are synthetic stressors and carry no claim of being measured clinical detector parameters.
