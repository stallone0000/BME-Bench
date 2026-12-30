| Run | Reward | Passed | Failed | Seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|
| Harbor oracle | 1.0 | 20 | 0 | 31.198859 | 0 |
| Harbor nop | 0.0 | 1 | 19 | 14.820493 | 0 |
| nop | 0.0 | 1 | 19 | 16.238 | — |
| standalone-bypass | 0.0 | 0 | 1 | 0.000 | — |
| naive | 0.0 | 1 | 19 | 26.885 | — |
| strong-competent-baseline | 0.0 | 3 | 17 | 42.476 | — |
| adaptive | 0.0 | 3 | 17 | 48.304 | — |
| archived | 1.0 | 20 | 0 | 39.816 | — |

| Axis | Ceiling | Oracle | Reserve | Strong | Adaptive | Archived oracle |
|---|---:|---:|---:|---:|---:|---:|
| Magnitude mean | 0.00385 | 0.001753357227 | 54.458% | 0.005586304210 | 0.005577536525 | 0.001948347449 |
| Detail mean | 0.0164 | 0.007023232789 | 57.175% | 0.014981984223 | 0.025207542378 | 0.007907150400 |
| Unseen mean | 0.0156 | 0.008547267559 | 45.210% | 0.027170911131 | 0.029656702473 | 0.009676519205 |
| Calibration mean | 0.0048 | 0.002407357427 | 49.847% | 0.006895066029 | 0.007462808872 | 0.002737694064 |
| Air mean | 0.000435 | 0.000251531227 | 42.177% | 0.000964013815 | 0.000363540285 | 0.000247369515 |
| Inlier mean | 0.0122 | 0.007471119768 | 38.761% | 0.009172434496 | 0.008775965265 | 0.007515987843 |
| Magnitude max | 0.00531 | 0.002207653457 | 58.425% | 0.029757828357 | 0.006883805456 | 0.002482327305 |
| Detail max | 0.0237 | 0.008872538551 | 62.563% | 0.073448313635 | 0.029997289050 | 0.009943753837 |
| Unseen max | 0.0214 | 0.015516373802 | 27.494% | 0.134458968872 | 0.046504715921 | 0.018145346412 |
| Calibration max | 0.00672 | 0.004144701065 | 38.323% | 0.029978975198 | 0.010014036537 | 0.005243379398 |
| Air max | 0.000755 | 0.000324013385 | 57.084% | 0.001749120945 | 0.000455553351 | 0.000317951408 |
| Inlier max | 0.0221 | 0.010722481879 | 51.482% | 0.025904416087 | 0.011644932632 | 0.010765794362 |
| Peak max | 1.12 | 0.816518299654 | 27.097% | 0.817046564863 | 0.815617537704 | 0.816232358921 |

| Scan | Oracle failures | Strong failures | Adaptive failures | Archived oracle failures |
|---|---|---|---|---|
| compact0 | pass | Air | Unseen, Calibration | pass |
| compact1 | pass | pass | Unseen, Calibration | pass |
| compact2 | pass | pass | Unseen, Calibration | pass |
| oblique0 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| oblique1 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| oblique2 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| periodic0 | pass | Magnitude, Detail, Unseen, Calibration, Air, Inlier | Magnitude, Detail, Unseen, Calibration | pass |
| periodic1 | pass | Air | Magnitude, Detail, Unseen | pass |
| periodic2 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| impulses0 | pass | Air | Magnitude, Detail, Unseen | pass |
| impulses1 | pass | Air | Magnitude, Detail, Unseen | pass |
| impulses2 | pass | Air | Detail, Unseen, Calibration | pass |
| navigator0 | pass | Air | Detail, Unseen | pass |
| navigator1 | pass | Air | pass | pass |
| navigator2 | pass | Magnitude, Detail, Unseen, Calibration, Air, Inlier | pass | pass |
| variable0 | pass | Unseen, Air | Magnitude, Detail, Unseen, Calibration | pass |
| variable1 | pass | Unseen, Air | Magnitude, Detail, Unseen | pass |
| variable2 | pass | Unseen, Air | Magnitude, Detail, Unseen, Calibration | pass |

oracle 82700 KiB  
strong-competent-baseline 92188 KiB  
adaptive 92592 KiB  
archived 83116 KiB  
