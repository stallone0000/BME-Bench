# Round 2 engineering report

**Ready for independent grading.** The unchanged archived solver reproduced every original metric, then failed 55 of 66 numerical checks on Round 2 while retaining all 14 other checks. All six controls earned 0.0. The reference earned 1.0 in each of four isolated Docker runs on linux/arm64.

## What changed

The archived winner already corrected receiver distortion, considered both conduction patterns, tracked effort and placement and used the optical pulse during total electrical loss. Round 2 preserves the method signature, the first 35 lines of the model, the complete frozen receiver and the same paired calibration format. The previous implementation runs without edits. Its old target family cannot represent two new transient fields outside the ordinary calibration trajectory.

This remains one engineering exercise in simultaneous twelve-lead reconstruction. The encoder retains patch, position and channel embeddings, masked attention and residual blocks. The channel-specific linear projection matches the upstream implementation after newline normalization. The pretraining payload is unchanged. PROVENANCE.md records the source and distinguishes the upstream reconstruction experiments from the synthetic additions. The simulator and error limits have no clinical validation.

Two unannounced, signed repolarization episodes vary in order, duration, amplitude and spatial direction. One has opposite ST and late polarity, the other concordant polarity. A third, continuously changing background field also biases quiet beats. All three are projected through the subject's lead geometry. The reflected pulse carries imperfect information about the transient fields. Response magnitude and transit offset vary between subjects, and a separate drifting reflection can obscure a transition. A single device contact can introduce a plateau independent of all these physiological changes. Ordinary conduction, recovery, acquisition gain and placement can also change during the record.

The public specification gives the measurement law. It does not expose episode labels, timing, sign, drift, calibration generation parameters or random seeds to the head. The estimator must distinguish physiology from artifacts in a single pass. A separate worker receives only one completed beat and mask at a time with a fresh subject instance. The parent reads a full output before sending the next beat. No later revision is possible through this interface. The two processes share a container, so this is an enforcement mechanism for data flow and does not provide hostile-code isolation.

Each population contains 1,152 subjects and 36,864 committed beats, including 9,216 total electrical outages. The six criteria separately measure waveform fidelity, QRS excursion, ST fidelity during episodes, false ST displacement on quiet beats, pointwise late morphology and outage reconstruction. Quiet beats still have background variation. Errors cannot cancel across the episode boundary or across opposite late polarities. Four lead pairs, three contact conditions, three activity schedules and the pool each have six mandatory ceilings. The overlapping groups are marginal checks. The 36 factorial cells are balanced. The pool counts each recording once.

## Private reference and calibration

The reference registers two conduction hypotheses to the retained readout with a robust local fit, accommodating the moving electrical axes, timing, effort, baseline and vascular nuisance effects. A causal distribution over possible signed run histories combines evidence about the two fields over time. It updates response estimates, adjusts the background and vascular terms through their joint covariance with inferred loads, and repeats registration conditional on the inferred state. Only the array of possible histories is shared. All posterior weights and subject measurements live on the head. No fitted subject, seed, test row or label is embedded.

An early continuous fit reproduced too many spurious quiet-beat deviations. The stronger gated control uses persistence, winner selection between fields, different thresholds during loss, and amplitude smoothing. It retains the same full physiological fit. A duration-aware pilot reduced both active and quiet ST errors. Conditioning a second fit on that decision improved quiet fidelity further. Response calibration on development and a separate pilot exposed the expected trade-off. In the development pool, correcting for attenuation reduced ActiveST from 37.57 to 32.94 µV and raised QuietST from 18.73 to 19.68 µV. The final limits account for both. The earlier pilot logs have provisional grading limits and are not final verdicts.

## Evidence and repeatability

The archive contains the winning solver’s editing commands. The private control in a-controls/r1_winner installs the two files recovered by replaying its eight code-writing steps. SHA-256 replay checks matched. In a fresh Docker invocation the old grader returned 80/80 and all 66 original JSON metrics agreed at full precision. The installer uses the same two files with both graders. See round2/replay.log, trial.json, replay-match.log and replay-hashes.log.

Initial calibration used two independent 576-subject panels. A third panel (1080148363) passed every check but had four margins outside the requested band, spanning 14.172% to 27.698%. That panel became calibration data. The final population doubles each cell to reduce sampling variation. Initial ceilings used the three-panel mean divided by 0.805, rounded to 0.01 µV. The final grader always scores the full 1,152-subject population. Its development seeds are 207413631 and 1840035716. A first double-sized check on seeds 1327368751 and 710656328 passed every limit, with two high margins on ActiveST (25.21% for I + II and 25.44% for Brisk). This pair is also calibration data. The I + II ceiling went from 42.95 to 41.85 µV and Brisk from 41.93 to 40.75 µV. The generator and reference stayed frozen. See round2/calibration2/.

A further pair (3744370488 and 561875867) passed 80/80 but had a 14.27% margin on Gradual QuietST. It joined calibration. Only this ceiling changed, from 23.81 to 24.45 µV. See round2/calibration3/changes.diff.

The next two pairs (4248873265 with 2955307315, 662266527 with 1329545331) passed 80/80 twice each. The first had three high margins for I + II (ActiveST 26.52%, Late 24.27%, Outage 24.20%). The second had a 14.54% margin for V2 + V5 ActiveST. All raw receipts, the precommitted repeat plan and full comparison remain in round2/calibration4/. These are calibration data. The last four changes brought the I + II ceilings to 41.55, 21.16 and 28.76 µV and V2 + V5 ActiveST to 40.24 µV. Individual populations can vary outside the target headroom band. The final task was frozen before the draw of 1619678865 and 2652861447. Only the seed tuple differs in the independent validation copy.

Headroom is 100 × (limit − measured error) / limit, computed without rounding. Development ranged from 15.406% (I + II, ActiveST) to 22.699% (V2 + V5, ActiveST). The independent validation pair ranged from 15.469% (Motion, QuietST) to 23.134% (Loss, ActiveST). Each population's repeat matched all 66 values exactly. The maximum reference wall time was 225.84 s, giving 5.18× inside the internal 1,170 s budget. The highest combined reference RSS was 1216.1 MiB against 3,072 MiB. The headroom range applies to all numerical waveform checks. Runtime and memory are separate resource checks.

For each ceiling, the higher of the two measured errors leaves 15.406% to 20.239% headroom. Of the 132 individual population-by-ceiling measurements, 132 fall in the 15–24% band. The complete numerical comparison is in round2/metrics.csv.

## Control matrix

All errors below are pooled µV. Groups count failed marginal rows out of ten, excluding the pool. The detailed 66-row comparison is in round2/metrics.csv.

| Candidate | Reward | Passed | Groups | Wave | Excursion | ActiveST | QuietST | Late | Outage | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development-1 | 1.0 | 80/80 | 0 | 14.168 | 28.749 | 33.302 | 19.456 | 16.697 | 23.215 | 177.06 | 1215.5 |
| development-2 | 1.0 | 80/80 | 0 | 14.168 | 28.749 | 33.302 | 19.456 | 16.697 | 23.215 | 225.84 | 1215.1 |
| confirmation-1 | 1.0 | 80/80 | 0 | 13.996 | 28.823 | 32.511 | 19.465 | 16.426 | 22.764 | 192.85 | 1216.1 |
| confirmation-2 | 1.0 | 80/80 | 0 | 13.996 | 28.823 | 32.511 | 19.465 | 16.426 | 22.764 | 222.52 | 1215.6 |
| r1_winner | 0.0 | 25/80 | 10 | 26.181 | 40.799 | 112.349 | 18.472 | 36.086 | 32.738 | 898.93 | 1043.9 |
| strong_competent_baseline | 0.0 | 58/80 | 10 | 16.327 | 29.470 | 42.375 | 27.495 | 19.644 | 25.348 | 156.27 | 1202.4 |
| continuous | 0.0 | 27/80 | 10 | 18.744 | 31.141 | 49.388 | 37.212 | 23.662 | 29.219 | 141.22 | 1201.6 |
| decoupled_or_static | 0.0 | 14/80 | 10 | 122.056 | 363.531 | 147.759 | 124.504 | 142.168 | 233.407 | 68.18 | 1013.5 |
| standalone_bypass | 0.0 | 79/80 | 0 | 14.168 | 28.749 | 33.302 | 19.456 | 16.697 | 23.215 | 212.57 | 1221.5 |
| nop | 0.0 | 4/5 | — | — | — | — | — | — | — | 1.03 | — |

- The previous winner completed every beat and passed both interventions. Its failed pooled axes were Wave, Excursion, ActiveST, Late, Outage.
- The strong online control missed 22 numerical checks across 10 marginal groups plus the pool. Its failed pooled axes were ActiveST, QuietST.
- The continuous control fits both transient fields and background jointly without discrete episode selection. The static control fits a subject-specific ridge map from the paired calibration. Both produce full streams.
- The standalone branch independently loads the correct receiver coefficients, projects tokens and runs the complete reference estimator. It passes all accuracy checks. Only the zero-readout intervention rejects it. The untouched starter raises NotImplementedError on the interface smoke.

The full-sized winner replay began before the final five ceiling adjustments. Its original receipt is preserved. The generator, reference, receiver, worker and metric computations are byte-identical. A separate private Docker check verifies the snapshot differences and recomputes all 66 comparisons at full precision against the final ceilings. Every decision is unchanged. See round2/recheck.log. All other controls and all four final oracle runs use the final limits directly.

## Audit and delivery

The private audit checked all 66 limits, 200 single-sample perturbations, five invalid physical outputs, the full population masks, episode durations, amplitude and limb identities across development, validation and both final calibration panels. It tested permutation, fresh-instance replay and altered suffixes. The public smoke still makes one call on zeros. The nine public hashes are in PUBLIC-HANDOFF.md. A source scan found no attribution, mirror, personal or internal path markers. The payload contains only the flat numerical state. All grading used disposable offline containers, two CPUs and a 4 GiB memory cap. The dedicated tag was removed. See round2/README.md for reproduction and round2/cleanup.log for cleanup. This report concerns Role A's grader. Independent grading and any future blind solver outcome remain unverified.
