from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index('Edit the tail')]+'''Edit the tail of `model.py` after the line `    # BEGIN EDITABLE`. Maintain the static method
`GaussianBranchDisentangler.prepare(eeg, maps, calibration)`. The prefix including the marker and its LF is byte-checked. Local Python helpers are allowed. Work in /workspace. Only the integrated method counts. Use deterministic CPU computation with the supplied inputs and installed packages. No network, accelerators, checkpoints, verifier access, interprocess data exchange, retained cohort data, workspace writes during verification or stdout from the submission. The verifier compares workspace file paths, sizes and modification times before and after execution, excluding Python bytecode and __pycache__.

The harness imports the class once, then calls the method under torch.no_grad once per cohort. An isolated process executes the fixed deployment code. The last cohort is also replayed as the first call in a fresh worker. The largest absolute difference over all three returned float32 arrays must be at most 1e-5. The same interface, silence and workspace rules apply on replay.

Two CPUs, 4096 MiB container memory and 8192 MiB storage are allocated. The verifier has 600 s wall time including generation, scoring and replay. Each worker must start and report import success within 30 s. The 12 original prepare calls together have 240 s of elapsed time. Each request including array I/O must return within 70 s or the remaining prepare budget with a 5 s floor, whichever is smaller. Replay has its own 70 s. The sum of verifier peak RSS and the larger worker peak RSS sampled at response time must be at most 3072 MiB (Linux ru_maxrss in KiB divided by 1024).

'''+s[s.index('Inputs are read-only'):]
s=s.replace('48 calibration and 288','80 calibration and 320')
s=s[:s.index('The supplied maps')]+'''Columns 0, 1 and 2 of maps are left, midline and right cortical contributions. Columns 3 and 4 carry frontal ocular and temporal muscle interference. Each column has unit absolute peak. These individual pre-contact fields can overlap strongly and can have negative lobes.

Each source is a signed waveform in microvolts. Within each patch the only source frequencies are integers 8 through 12 Hz (lower band) and 18 through 22 Hz (upper band), endpoints included. Both sine and cosine components occur. Phase, spectral shape and interference strength vary. Band amplitude is time-domain RMS of the entire clean band waveform over the 200 samples with divisor 200. Interference can burst in both bands at once.

'''+s[s.index('The six coordinates'):]
s=s.replace('## Return value', '''## Instrument model

All operations below act within a patch. For band b let X_b be the 5 × 200 source matrix with cortical amplitudes A and the two interference rows. M is the supplied 16 × 5 map. Before replacement faults the 16 × 200 recording is

    Y = diag(g) B (sum_b f_b M X_b + P) + ones(16,1) q + U + E.

All unobserved quantities may vary across trials unless explicitly shared. The protocol specifies the physical constraints below. The joint distribution, assignments and particular draws are unknown.

* The positive band responses f_b are shared across an entire cohort, including calibration. They are constant within four consecutive epochs starting at windows 0, 3–5, 7–9 and 11–13 respectively (integer ranges inclusive). Each band uses each nominal log level −0.16, −0.07, 0.07, 0.16 once in unknown order with up to 0.03 absolute log deviation per epoch. These responses do not affect P.
* P is a known test waveform injected at the electrode inputs. Form H starting from [1] and replacing H with the block matrix [[H,H],[H,−H]] three times. For zero-based electrode e = 4r+c, use row (r+2c) mod 5 of H. For sample j define v(j) as the eight entries cos(2πkj/200), sin(2πkj/200) in that order for k = 31,37,43,49 Hz in increasing order. Then P[e,j] = 2.25 sqrt(2/8) times the dot product of that row with v(j), in microvolts. Phase resets at each patch.
* B is the identity except for disjoint pairs of horizontally or vertically adjacent electrodes. Each pair has the symmetric block [[1−h,h],[h,1−h]] with h in [0.13,0.36]. This mixing conserves the pair sum. Pairings and strengths are fixed until a trial-specific change at a window from 4 through 12 inclusive, then fixed again through window 15. Some pairs may persist. Up to six pairs can be present at once.
* g contains positive electrode gains. Natural log gains lie in [−1,1] with unknown absolute level. Smooth drift, electrode-specific offsets and jitter coexist with a possible jump at the bridge change and an independent common gain step at a window from 3 through 13. No unit-mean constraint applies.
* q is additive pickup common to all electrodes. It occupies both source bands with 5–9 microvolts RMS per band. U can add an isolated burst on at most one electrode per window in the same bands (4–22 microvolts RMS per band). These terms do not affect the test frequencies. E is independent zero-mean Gaussian white amplifier noise with cohort-specific standard deviation 1.65–2.00 microvolts.
* Up to six electrode rows per window can instead be replaced completely by a constant or broadband artifact with optional step. Replacement artifacts may cluster or persist across windows and erase the test waveform. There is no fault mask.

Each of four regimes has three independent cohorts. Wet emphasizes conductive bridging, motion emphasizes contact instability and bursts, overlap emphasizes spatially overlapping interference, and rapid combines signed fields, short responses and low signal levels. Regime labels are unavailable to the adapter. Trial-level instrument states are hidden even in calibration. Calibration C and S describe the clean cortical signals before all instrument effects.

## Return value''')
s=s[:s.index('## Acceptance')]+'''## Acceptance

The grader promotes posterior outputs and clean float32 targets to float64 before physical bounds and scoring. Define D = Ĉ − C and compute Z from clean C and S. For each error below take the square root of the arithmetic mean of all selected squared scalar residuals over trials and the indicated indices. Every cohort contains both suppressed and quiet coordinates.

| Error | Residual and selection |
|---|---|
| Suppression | D where C < −0.35 |
| Subject | Ŝ − S over all six coordinates |
| Change | D[w] − D[w−1] for w = 1 through 15, all coordinates |
| Lateralization | D[w,d] − D[w,d+2] for d in {0,3}, w = 3 through 13 |
| Reconstruction | Ẑ − Z over all windows and coordinates |
| Quiet | D where abs(C) < 0.05 within windows 3 through 13 |

For the pooled row combine all selected scalars across all 12 cohorts before taking each RMS. For every other row compute each RMS separately per cohort and take the maximum of the three cohort scores in that regime for that error. Both comparisons use the following inclusive ceilings.

TABLE

There is no rounding, clipping, alignment search or metric tolerance. All interface, integrity, determinism, resource and hard bound checks and every pooled and regime ceiling must pass for reward 1.0. Otherwise reward is 0.0.
'''
p.write_text(s)
