## Final Docker receipts

| Run | Passed / 191 | Failed regimes | Reward | Verifier seconds | Child peak KiB | Container peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev-oracle | 191 | 0 | 1.0 | 86.866 | 385988 | 705.81 |
| validation-oracle | 191 | 0 | 1.0 | 92.119 | 386716 | 706.33 |
| repeat-oracle | 191 | 0 | 1.0 | 101.918 | 387304 | 709.06 |
| repeat-validation-oracle | 191 | 0 | 1.0 | 101.578 | 386348 | 706.00 |
| dev-r0_winner | 161 | 4 | 0.0 | 195.938 | 388616 | 705.24 |
| dev-strong_competent_baseline | 161 | 4 | 0.0 | 101.661 | 366052 | 689.65 |
| dev-decoupled_or_static | 161 | 4 | 0.0 | 82.594 | 387640 | 706.71 |
| dev-standalone_bypass | 1 | 4 | 0.0 | 15.051 | 352688 | 647.84 |
| dev-nop | 1 | 4 | 0.0 | 22.338 | 352676 | 648.25 |

Both repeats reproduced all session metrics and checks exactly. Across both seeds the 30 accuracy limits leave 15.455% to 23.441% headroom. The slowest final oracle run gives 5.89× against 600 s and 5.69× against the 580 s watchdog. Child peak comes from wait4. The container column comes from cgroup memory.peak.

## Accuracy and separation

Errors are in ms for R, RR and T, mV for wave and cycle, and fractions for peak. Means use the unrounded session errors. Headroom is 100 × (1 − error / limit).

| Regime | Axis | Limit | Dev | Margin | Fresh | Margin | Strong | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recovery | R | 1.34 | 1.0808378 | 19.340% | 1.0627409 | 20.691% | 1.3923818 | 7.0942895 |
| recovery | RR | 1.96 | 1.5489504 | 20.972% | 1.5641168 | 20.198% | 2.0651328 | 4.9313452 |
| recovery | T | 1.59 | 1.2925178 | 18.710% | 1.289885 | 18.875% | 1.6436739 | 7.3929858 |
| recovery | wave | 0.0184 | 0.014622363 | 20.531% | 0.01444882 | 21.474% | 0.020133761 | 0.08726683 |
| recovery | cycle | 0.004 | 0.0032295288 | 19.262% | 0.0031593664 | 21.016% | 0.0043792775 | 0.014031836 |
| recovery | peak | 0.0506 | 0.039408078 | 22.118% | 0.040892396 | 19.185% | 0.068484295 | 0.14027016 |
| alternans | R | 1.31 | 1.0545828 | 19.497% | 1.0565716 | 19.346% | 1.4044456 | 11.210872 |
| alternans | RR | 1.94 | 1.5368652 | 20.780% | 1.6401704 | 15.455% | 2.0601655 | 22.268305 |
| alternans | T | 1.57 | 1.2830418 | 18.278% | 1.25386 | 20.136% | 1.6453449 | 5.7937433 |
| alternans | wave | 0.0183 | 0.014822502 | 19.003% | 0.014856253 | 18.818% | 0.020435436 | 0.12371484 |
| alternans | cycle | 0.00389 | 0.0031184583 | 19.834% | 0.003123751 | 19.698% | 0.0043141455 | 0.019007186 |
| alternans | peak | 0.0505 | 0.039806223 | 21.176% | 0.042564186 | 15.714% | 0.063611307 | 0.15056489 |
| reflection | R | 1.34 | 1.0982185 | 18.043% | 1.0487583 | 21.734% | 1.3703121 | 8.2101352 |
| reflection | RR | 2 | 1.6509798 | 17.451% | 1.5311726 | 23.441% | 2.0251933 | 7.2730619 |
| reflection | T | 1.55 | 1.2622613 | 18.564% | 1.2361262 | 20.250% | 1.5791619 | 7.8441472 |
| reflection | wave | 0.0201 | 0.0165859 | 17.483% | 0.01569726 | 21.904% | 0.021347382 | 0.10862191 |
| reflection | cycle | 0.00393 | 0.0032228651 | 17.993% | 0.0030956251 | 21.231% | 0.0041158461 | 0.016657901 |
| reflection | peak | 0.0515 | 0.043213058 | 16.091% | 0.040372457 | 21.607% | 0.061752239 | 0.13814307 |
| reposition | R | 1.33 | 1.0831303 | 18.562% | 1.0685441 | 19.658% | 1.5673583 | 7.1758091 |
| reposition | RR | 1.98 | 1.6015208 | 19.115% | 1.5838594 | 20.007% | 2.3485667 | 4.2437677 |
| reposition | T | 1.6 | 1.3054407 | 18.410% | 1.27021 | 20.612% | 1.8511875 | 7.060666 |
| reposition | wave | 0.0178 | 0.01456039 | 18.200% | 0.014224766 | 20.086% | 0.02223124 | 0.084977224 |
| reposition | cycle | 0.0039 | 0.0031762053 | 18.559% | 0.0032083193 | 17.735% | 0.0048392715 | 0.013678143 |
| reposition | peak | 0.0499 | 0.039525242 | 20.791% | 0.040068951 | 19.702% | 0.072449825 | 0.13673787 |
| pooled | R | 1.3 | 1.0791924 | 16.985% | 1.0591537 | 18.527% | 1.4336245 | 8.4227764 |
| pooled | RR | 1.93 | 1.584579 | 17.897% | 1.5798298 | 18.144% | 2.1247646 | 9.67912 |
| pooled | T | 1.56 | 1.2858154 | 17.576% | 1.2625203 | 19.069% | 1.6798421 | 7.0228856 |
| pooled | wave | 0.0182 | 0.015147789 | 16.770% | 0.014806775 | 18.644% | 0.021036955 | 0.1011452 |
| pooled | cycle | 0.00384 | 0.0031867644 | 17.011% | 0.0031467655 | 18.053% | 0.0044121352 | 0.015843766 |
| pooled | peak | 0.049 | 0.040488151 | 17.371% | 0.040974498 | 16.379% | 0.066574416 | 0.141429 |

| Run | Scored sessions | Largest absolute R error (ms) | Minimum RR (ms) | Largest peak deviation |
|---|---:|---:|---:|---:|
| dev-oracle | 160 | 6.017181 | 533.672962 | 0.069110 |
| validation-oracle | 160 | 6.201547 | 535.516597 | 0.068700 |
| dev-r0_winner | 160 | 33.271112 | 521.539303 | 0.287409 |
| dev-strong_competent_baseline | 160 | 14.405164 | 533.861427 | 0.169990 |
| dev-decoupled_or_static | 160 | 27.341137 | 521.516880 | 0.136823 |

The minimum separation requirement is 450 ms. The last table reports raw extrema for inspection. Peak is scored as the regime or pooled mean of session maxima. The R timing score is the mean absolute error.
