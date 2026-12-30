# Independent verification of multiplexed tissue imaging

The ten public hashes matched the handoff. Inspection found no identifying references, local paths or mirrors. The authorized arm64 image inherits root. The public CPU contract and zero GPU allocation agree. The acquisition, registration, interpolation, decoding and cell-assignment stages operate on simulated detector arrays. The fixed package uses the upstream registration and decoding kernels with the public tie rule. The complete external repository is unnecessary at runtime.

I set the previous tests aside unread and implemented the generator and grader from the public files before running the oracle. I did not inspect solution source. After the first run I removed a redundant early watchdog cutoff, froze the final files in `b-controls/frozen.sha256` and reran all controls. Field selection and limits stayed fixed.

## Execution and scoring

Harbor 0.28.0 copies the tests into the main container. Each run stages only the five allowed package files and verifies the three fixed files byte for byte. An isolated unprivileged worker uses Landlock and receives read-only arrays. The parent runs the trusted coarse alignment, geometric checks, resampling and export, with bounded binary responses from the worker. It scores one-to-one assignments in original order using weighted squared distances and the specified unmatched cost. Crashes and incomplete runs fail closed. The 580 s deadline sits inside the 600 s Harbor timeout. Combined resident memory is sampled every 80 ms against 3 GiB. Very brief spikes may escape sampling.

Each of 12 fields has equal weight in each mean. Each field and the six-axis mean form 13 mandatory cases in total. All 78 numerical comparisons must pass, alongside the interface checks. A failed worker leaves unrun cases marked incomplete. Regime seeds start at 471093 and increase by 137. Fields vary affine distortion, visibility, brightness, independently lost bits, overlap, colour mixing, debris, read noise, axial coverage, gain and panel size. Site counts are rejection sampled within the contract. Private boundary tests cover invalid geometry, malformed arrays, mask and coordinate violations, a legal active/blank tie and a one-ULP change that selects the blank.

## Results

| Run | Passed | Failed | Reward | Verifier s | Job s | Harbor errors |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 13 | 0 | 1.0 | 14.671837 | 31.912 | 0 |
| nop | 0 | 13 | 0.0 | 0.690081 | 19.143 | 0 |
| standalone-bypass | 0 | 13 | 0.0 | 0.153 | — | — |
| static | 0 | 13 | 0.0 | 4.024 | — | — |
| strong-competent-baseline | 0 | 13 | 0.0 | 7.882 | — | — |

The timeout is 40.9 times the measured oracle verification interval. Peak sampled oracle RSS was 305.8 MiB. Harbor intervals come from trial and job timestamps. Direct Docker controls use internal verifier time.

The standalone program computed and saved peaks outside the submitted modules. Its results were ignored. The static method used translation alone and classified local maxima by spectral correlation. The competent method iteratively refined fiducial centres, fit affine correspondences, unmixed detector colours, corrected gains, fit robust Gaussian peaks and grouped them by code with exclusive peak use. It completed all fields. No numbered previous round or archived winner was identified for this task.

## Error margins

Headroom is 100 × (1 − error / limit). Displayed values are rounded after scoring.

| Axis | Oracle mean | Strong mean | Mean limit | Margin | Worst oracle | Field limit | Margin | Worst field |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| registration | 0.00275303 | 0.00337441 | 0.013 | 78.82% | 0.00338856 | 0.0175 | 80.64% | compact |
| miss | 0.04652666 | 0.16021003 | 0.066 | 29.51% | 0.05810811 | 0.083 | 29.99% | crowded |
| fdr | 0.01065772 | 0.00920404 | 0.015 | 28.95% | 0.01771654 | 0.029 | 38.91% | axial_crop |
| localization | 0.10149001 | 0.13757494 | 0.143 | 29.03% | 0.12824012 | 0.168 | 23.67% | crowded |
| photometry | 0.09970833 | 0.09715761 | 0.133 | 25.03% | 0.11219720 | 0.143 | 21.54% | crowded |
| profile | 0.06033448 | 0.17250227 | 0.086 | 29.84% | 0.07560976 | 0.105 | 27.99% | compact |

## Discrimination by field

| Field | Oracle miss | Strong miss | Oracle profile | Strong profile | Strong failed axes |
|---|---:|---:|---:|---:|---|
| compact | 0.0512195 | 0.1829268 | 0.0756098 | 0.1975610 | miss, profile |
| shear | 0.0509804 | 0.1588235 | 0.0627451 | 0.1705882 | miss, profile |
| dim | 0.0288462 | 0.1038462 | 0.0403846 | 0.1134615 | miss, profile |
| crowded | 0.0581081 | 0.2148649 | 0.0689189 | 0.2243243 | miss, localization, profile |
| bleed | 0.0402802 | 0.1558669 | 0.0490368 | 0.1628722 | miss, profile |
| debris | 0.0500000 | 0.1666667 | 0.0616667 | 0.1733333 | miss, profile |
| dropout | 0.0458453 | 0.1418338 | 0.0587393 | 0.1561605 | miss, profile |
| read_noise | 0.0548387 | 0.1838710 | 0.0693548 | 0.2000000 | miss, profile |
| axial_crop | 0.0403846 | 0.1480769 | 0.0576923 | 0.1634615 | miss, profile |
| gain_spread | 0.0474576 | 0.1440678 | 0.0610169 | 0.1559322 | miss, profile |
| long_drift | 0.0418680 | 0.1384863 | 0.0595813 | 0.1529791 | miss, profile |
| large_panel | 0.0484914 | 0.1831897 | 0.0592672 | 0.1993534 | miss, profile |

Native outputs are in the task's oracle and nop job directories under `synth/b-verify-jobs`. The other control scripts, logs, boundary probes and report generator are in `b-controls/independent`.
