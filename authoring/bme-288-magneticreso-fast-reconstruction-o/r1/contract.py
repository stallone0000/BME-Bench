from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('two numerical outputs.', '''two numerical outputs. On an independent invocation the verifier checks that calibrate calls Calibration.estimate at least once and that its final estimate is a finite floating NumPy array with the returned field shape and maximum absolute difference from the returned field ≤1e−10. The first scan is repeated after the suite in the same worker. Both outputs must agree with their first values to maximum absolute difference ≤1e−10.''')
s=s.replace('at most 3 GiB total memory including the scanner. Verification has a 600 s limit.', '''at most 3072 MiB for the sum of scanner and persistent worker peak resident memory (Linux VmHWM). The probe has 60 s. Each worker response has 45 s including startup on the first request. The worker must exit successfully within 10 s of EOF. The suite through worker shutdown including probe, all scans and repeat has 540 s inside the 600 s verifier timeout.''')
s=s.replace('C=8 prewhitened','C=8').replace('Complex receive maps at the reference pose.', 'Nominal complex receive maps at the reference pose.').replace('Receive maps at each actual pose','Nominal receive maps at each actual pose')
s=s.replace('| te |', '''| pilot | L,C,N/2,N/2 | Low-flip complex coil pilot on the same object grid as nav. |
| cov | C,C | Known Hermitian positive-definite complex imaging noise correlation matrix, unit diagonal. |
| te |''').replace('additive complex white noise','additive complex imaging noise')
s=s[:s.index('The latent continuous')]+'''## Unobserved calibration state

The field F is in [−65,65] Hz. Its smooth low-order background can have local susceptibility lobes superimposed. A bipolar navigator has signal at shot l and pixel r

`nav[e] = a exp(−d times[e]) exp(i (b + 2π times[e] F + (e mod 2) P + error[e])) + noise[e]`.

Here a≥0, b and d (4–15 per second on graded scans) are unknown and can vary across pixels and shots. P is an unknown shot-dependent affine phase in x,y with intercept magnitude ≤3.4 rad and slopes of magnitude ≤5.4 rad/FOV. It affects only odd navigator echoes and is absent from imaging. Sparse phase contamination can cover the full circle at one echo per affected pixel. Navigator noise is independent circular complex Gaussian with RMS magnitude 0.08–0.10 on graded scans. Graded echo times in milliseconds are within 0.36 of (2,6,12.5,25.2,38). No exact temporal smoothness or common phase across pixels is guaranteed.

The nominal sensitivity maps exclude a fluctuating electronic response G[l,c]. This response is spatially constant per channel and shot. Common amplitude and phase are tracked, so the sum over c of principal complex logs of G[l,c] is zero for each l. The absolute log-magnitude is ≤0.40 and absolute phase ≤0.87 rad. A separate pilot measures

`pilot[l,c,r] = u[l,r] G[l,c] moving[l,c,r] + noise[l,c,r] + impulse[l,c,r]`.

Here r denotes the corresponding even-indexed full-resolution pixel. The unknown complex magnetization u is common to all channels at each location and shot. It has tissue-dependent magnitude and arbitrary phase. Independent circular complex Gaussian pilot noise has RMS magnitude 0.025–0.033. Sporadic additional independent circular complex Gaussian impulses (RMS 0.32 when present) affect individual channel observations. Exact zeros across all echoes or all pilot channels mark missing observations, including contiguous holes. Calibration noise is independent of imaging noise.

Hidden scans vary field excursions, drift and sudden changes in receiver response, continuous and abrupt pose changes, anatomy, echo time, trajectory, outliers, missing data and noise coupling. No regime labels or clean measurements are supplied. The noiseless interface example uses neutral settings. No diagnostic use is intended.

'''+s[s.index('## Local operator'):]
s=s.replace('X[r] moving[l,c,r]', 'X[r] G[l,c] moving[l,c,r]').replace('Noise is independent across channels, shots and acquired samples, with real and imaginary variance sigma²/2.', '''Imaging noise n is added after G. It is zero-mean circular complex Gaussian, independent across shots and acquired indices, with E[n nᴴ] = sigma² cov for the channel column vector. Each real or imaginary component has variance sigma²/2.''').replace('reference maps, integer g','reference maps, unit gains, integer g')
s=s.replace('Let `v[i,l] = sum_{o,h,c} |B[i,l,o,h,c]|² / C`.', '''For each distinct h let B_h be the C by C matrix of those coefficients with rows o and columns c. Let `v[i,l] = sum_h trace(B_h cov B_hᴴ) / C`.''')
p.write_text(s)
