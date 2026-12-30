## Calibration history

An exploratory pilot of 600 systems per regime used stronger instantaneous links and provisional limits. The final generator uses 1,000 per regime with instantaneous magnitudes from 0.18 to 0.60, allowing weaker direct links to compete with delayed effects. The development and calibration streams were 75321641 and 18400211. Initial losses are in pilot2.json and calibrate.json. The early pilot limits were placeholders and are excluded from the final evidence.

The first independent stream, 438701273, passed all checks on the initial limits but left 13.76%, 13.43% and 13.73% margins on R3 ancestry, indirect ancestry and cross-lag error. It became calibration evidence. See r1/trial/. The final R3 ceilings on those metrics rose from 0.140, 0.179 and 0.369 to 0.143, 0.183 and 0.377. The pooled cross-lag limit rose from 0.285 to 0.289, while the R2 ancestry limits fell from 0.124 and 0.189 to 0.123 and 0.188. No simulator, oracle, mask or loss formula changed in this recalibration.

The task hashes were frozen before running fresh validation seed 938724451. Only the seed is changed by the validation mount. Every final result below is a new end-to-end run. The observed margins apply to these finite suites. They do not guarantee identical margins for every independent simulator or future seed.
