## Native Harbor 0.28.0

| Agent | Pass | Fail | Reward | Exceptions | Verifier seconds | Timeout multiple |
| --- | --- | --- | --- | --- | --- | --- |
| oracle | 91 | 0 | 1.0 | 0 | 59.059897 | 10.16 |
| nop | 1 | 90 | 0.0 | 0 | 7.56106 | 79.35 |

## Manual controls on the frozen suite

| Control | Pass | Fail | Reward | Peak bytes | Failed families |
| --- | --- | --- | --- | --- | --- |
| nop | 1 | 90 | 0.0 | 121057280 | deformation (13), impulse (13), interface (13), markers (13), midpoint (12), moment (13), tissue (13) |
| bypass | 0 | 1 | 0.0 | 51621888 | host (1) |
| static | 13 | 78 | 0.0 | 518778880 | deformation (13), impulse (13), interface (13), markers (13), moment (13), tissue (13) |
| archived | 89 | 2 | 0.0 | 603922432 | deformation (1), tissue (1) |
| strong | 90 | 1 | 0.0 | 526315520 | tissue (1) |
| cauchy | 91 | 0 | 1.0 | 527011840 | none |

## Numerical comparison

| Gate | Axis | Ceiling | Oracle | Oracle margin | Strong Huber | Cauchy | Archived |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | tissue | 0.01405 | 0.0030162710268445392 | 78.5319% | 0.008963799622300908 | 0.0030787055759185756 | 0.01008317226683518 |
| pooled | interface | 0.00205 | 0.0007220248170392965 | 64.7793% | 0.0016559536300258567 | 0.0007321115022968721 | 0.001718299034013571 |
| pooled | impulse | 0.000955 | 0.00010034566785005067 | 89.4926% | 0.0004238976654789889 | 0.00010141764986225095 | 0.0004327983076943895 |
| pooled | moment | 0.00121 | 0.00010278332353633403 | 91.5055% | 0.0005196571209188941 | 0.00010447123838625211 | 0.0005575787876020453 |
| pooled | markers | 0.00271 | 0.0004818618273452636 | 82.2191% | 0.0012860368267984883 | 0.0004862277823379408 | 0.0013592759409292927 |
| pooled | deformation | 0.0072 | 0.0015800475451710906 | 78.0549% | 0.004804999149938253 | 0.0016042565338214383 | 0.00514118644581 |
| worst | tissue | 0.0256 | 0.00626625147395066 (#11) | 75.5225% | 0.025969734439686865 (#2) | 0.006406529269609712 (#11) | 0.028760434558388566 (#2) |
| worst | interface | 0.00575 | 0.0017745604141305982 (#7) | 69.1381% | 0.0034272630736494943 (#3) | 0.0017988400837236661 (#7) | 0.0032536225722082767 (#3) |
| worst | impulse | 0.0027 | 0.00021548867737423416 (#7) | 92.0189% | 0.0007622883817400657 (#11) | 0.00021808998521180093 (#7) | 0.0007755790183421876 (#11) |
| worst | moment | 0.00378 | 0.0001877225792955637 (#7) | 95.0338% | 0.0007852847654781327 (#3) | 0.00018956970861471275 (#7) | 0.0009048717668369541 (#3) |
| worst | markers | 0.00685 | 0.0010770844529143773 (#3) | 84.2761% | 0.002345676316428066 (#11) | 0.0010777542412399867 (#3) | 0.0023027429135857084 (#11) |
| worst | deformation | 0.01375 | 0.0040603927083004065 (#3) | 70.4699% | 0.01371565499332423 (#11) | 0.004182681840648984 (#3) | 0.01408668145830957 (#11) |

Specimen IDs are zero-based. Margin is 100 × (1 − error / ceiling). Pooled errors weight each specimen equally. All 12 midpoint discrepancy ratios are zero.
An instrumented rerun with a 3 GiB cgroup reproduced every result, peaked at 533082112 bytes and measured maximum contact residual 1.621184728244533e-06 mm/ms against 0.0002 across 36 processes.
