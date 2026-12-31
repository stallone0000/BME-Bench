# Calibration record

The first oracle and phantom generator were fixed before preliminary seed 2049665592. Acceptance limits were calibrated against reconstruction errors, separately from fitting the oracle. The first numerical trials motivated a higher proportion of high-SNR sessions to discriminate localization from residual fitting. The resulting twelve regimes have remained fixed.

Seed 202074993 exposed a worst peak margin of 8.78% with the 0.325 band B limit. This motivated additional room for the session limits. Seed 1029768689 then had peak margins of 14.83% pooled and 14.99% worst with 0.270 and 0.302 limits. These became 0.277 and 0.306. All controls and two consecutive runs of both final suites use the published limits. The preliminary results below are rescored from logged rows for transparency. They are not the independent generalization check. In particular the original calibration seed 2049665592 sits just below 15% on its worst individual peak margin.

After threshold freeze an additional seed (1887457144) passed but showed poor calibration convergence for one amplifier profile. Its archived runs are before1.log and before2.log. This motivated a relative gain convergence check and up to four extra iterations. The adapter never sees the seed, session number, band or true gains. The file regression.log records the repeat on that profile. A further independent seed was drawn for the final paired verification. No ceiling changed during this repair.

Column order is current, direction, transport, peak, field. Percentages are relative to the error ceiling.

| Suite | Pooled margins (%) | Worst-session margins (%) |
|---|---|---|
| 276303 | 18.284082 / 18.598832 / 18.603814 / 20.353658 / 18.588987 | 19.521206 / 20.248883 / 21.432315 / 22.941445 / 21.282325 |
| 2049665592 | 18.250298 / 20.022356 / 18.982210 / 18.818901 / 19.800072 | 15.717211 / 16.823493 / 15.383856 / 14.636160 / 17.263201 |
| 202074993 | 17.230247 / 21.559479 / 17.529058 / 17.197596 / 20.167593 | 19.784415 / 16.517813 / 16.418265 / 15.297771 / 16.266659 |
| 1029768689 | 17.148073 / 20.606468 / 17.911604 / 16.985778 / 20.182932 | 16.723850 / 22.715332 / 21.526583 / 16.098917 / 20.749507 |
