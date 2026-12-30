# Independent verification and repair request

The frozen oracle failed two mandatory checks. Keep the thresholds and fixtures fixed for repair. Improve local gain estimation through loss bursts and rate recovery on slowly varying low-frequency pulses. Check discrete readout sensitivity in the correlated-color regime as well.

## Public review and freeze

All nine manifest digests matched. Public source review and byte scans including the calibration found no provenance or local identifiers. The authorized arm64 neuro-signal image inherits root. The optical measurement and fixed neural quantization pipeline constitute a real system task. The public contract defines offline access, physical units, aggregation and rate ties. No causal or GPU requirement applies.

I moved the pre-existing verifier and B files to archive.yHXKb2 without consulting their contents before writing the new suite. blind-freeze.sha256 covers all eight verifier files before solution access. Rechecking those hashes after the runs succeeded. No threshold or workload was tuned to oracle output.

## Verification design

The generator uses independent seeded 30 Hz clips with modulated asymmetric pulses, random stratified passive sites, quadratic illumination, local drift, reflected color, density persistence, linear-intensity mixing, signal-dependent noise and 12-bit digitization. Missing frames are applied after persistence. The 12 regimes emphasize chromatic interference, dim exposure, quadratic light, persistence, burst dropout, drift, correlated color, weak perfusion, occlusion, clipping from glare, slow pulses and fast pulses. Each has three subjects. Only the public codec screens clean targets for intrinsic distortion. An ideal-input replay passed all bounds with worst regime rate 0.123810 bpm and maximum window error 0.4 bpm.

The main-container script initializes failure logs before running. A separate unprivileged worker receives one acquisition at a time in shuffled order. Read-only input buffers, source and calibration digests, shape, dtype, finiteness and signal range checks protect the interface. Only raw logits and waveform bytes cross back. The parent uses pristine modules to rerun spatial convolution, sigmoid, encoding, hard code selection and decoding. No candidate file supplies scores. Each completed suite counts two integration checks, 36 physical checks, 12 equally weighted regime checks and one pooled check. All are mandatory. Invalid submissions stop early. No malformed camera inputs outside the contract are supplied.

The worker has a 500 s deadline and 3 GiB RSS checks using worker high-water memory and sampled aggregate RSS. Sampling can miss short child-process spikes. This is not a hardened sandbox. Harbor defaults to public networking because task.toml omits network_mode. The verifier requires no network. The independent Docker replay enforced no networking, two CPUs and 3 GiB including swap and reproduced every Harbor oracle case and metric exactly.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 49 | 2 | 9.306690 | 0 |
| nop | 0.0 | 1 | 1 | 3.484484 | 0 |

The 600 s budget covers 64.47 times the oracle verification duration. Oracle inference took 7.351201 s with 584000 KiB sampled peak. Native job names use the task ID with -oracle and -nop suffixes. Copies of verifier logs are in b-controls/harbor-oracle and b-controls/harbor-nop.

## Offline wrong controls

| Control | Reward | Passed | Failed | Failed regimes |
|---|---:|---:|---:|---:|
| Untouched starter | 0.0 | 1 | 1 | Interface |
| Standalone chrominance bypass | 0.0 | 1 | 1 | Interface |
| Static map and bandpass median | 0.0 | 2 | 49 | 12 |
| Robust joint regression | 0.0 | 39 | 12 | 10 |
| Archived alternating winner | 0.0 | 34 | 17 | 8 |

The independent strong implementation interpolates outliers, inverts persistence, filters the density components and iterates weighted quadratic field, bounded color, rank-one gain and robust temporal fits. Its pooled waveform error 0.180594782 and representation error 0.236500649 exceed 0.155 and 0.195. The archived winner matches the prior alternating implementation byte for byte and misses pooled map error at 0.285884267 against 0.255. Reproduce with b-controls/run.sh nop standalone static strong alternating.

## Oracle margin against each ceiling

Headroom is 100 times one minus measured error divided by ceiling. Decisions use unrounded values.

| Scope | Metric | Oracle | Ceiling | Headroom |
|---|---|---:|---:|---:|
| pooled | wave | 0.112985878 | 0.155 | 27.11% |
| pooled | slope | 0.210555981 | 0.35 | 39.84% |
| pooled | rate | 0.242460317 | 0.25 | 3.02% |
| pooled | representation | 0.151494192 | 0.195 | 22.31% |
| pooled | map | 0.122227132 | 0.255 | 52.07% |
| dropout | wave | 0.121363582 | 0.19 | 36.12% |
| weak | slope | 0.245313795 | 0.49 | 49.94% |
| slow | rate | 0.338095238 | 0.33 | -2.45% |
| persistence | representation | 0.174592809 | 0.21 | 16.86% |
| dropout | map | 0.151991913 | 0.3 | 49.34% |
| correlated/2 | peak_rate | 0.900000000 | 0.9 | 0.00% |
| quadratic/1 | amplitude | 1.845495870 | 2.45 | 24.67% |
| weak/2 | change | 1.574578002 | 2 | 21.27% |
| dropout/0 | peak_map | 1.315714103 | 1.3 | -1.21% |
