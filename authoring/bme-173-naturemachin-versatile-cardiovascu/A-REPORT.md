# Round 2 verification for the cardiac telemetry receiver

## Scope

The same CPU four-slot cardiovascular diffusion network runs all six transitions for each candidate and noise probe. Its borrowed decoder supports interrupted channels. The locked final waveform drives the event encoder. An unmasked phantom beat supplies the separate Target label. See PROVENANCE.md for the upstream mapping, fitted parameters and distinctions between the paper and synthetic instrument. The publication, implementation, weight and license checks were repeated. No patient data or clinical performance claim is involved.

The receiver tracks a shunt that diverts charge for one gate after each pulse, including the boundary between beats. Gate 3 status arrives a beat late. All current pulses generate records immediately. If radio service falls behind, backlog changes the next sampled waveform and burst probability. The same burst controls covariance, status reliability and actual service. Lost records and shunted charge cannot be recovered. The ten-beat forecast evaluates a single-use reserve on the first future calm beat entering full. Ordinary acquisition never consumes this hypothetical slot.

## Independent checks

The development grader retains the archived process harness, phantom construction and independent path replay. A worker gets one request at a time over a blocking pipe. It has no future frames in its input. The controller checks frozen weights, model hook, bank replay, pressure, read-only arrays, prefix causality, episode permutations, exact small traces and reset. The simulator checks charge and record conservation. Six translation and six restoration routes each contribute 1,024 independent 16-beat episodes, giving 196,608 scored beat windows per run. Scores use only the committed observations and outputs, private bank and latent labels.

The solution uses a compiled C accumulation loop with NumPy likelihoods and a survival recursion. The grader enumerates calibration transitions and uses first-hit probabilities by individual future delay. An additional Docker check compared 131,328 state-conditioned forecast laws across three instruments including maximum dimensions and a single preset and age. The largest difference was below 9e−16. On the two smaller instruments it checked both online outputs for eleven beats, with maximum error below 3.3e−15. See logs/crosscheck.log. The public smoke exercises only shapes, dtypes and finiteness.

## Limits and repetitions

The development draws were 175359 and 661713. Pre-calibration logs pre.log and pilot.log used provisional unit limits solely to collect measurements. setlimits.py took each pair's arithmetic mean divided by 0.805 for routes or 0.821 for pooled scores, rounded to six decimals. Each pooled limit is strictly smaller than the mean of the corresponding route limits. The final public table and private limits were frozen before testing draw 890250031. It redraws all episode states, bursts, symbols and Gaussian noise on the fixed calibrated instruments. It does not measure transfer to new instrument families. The six small calibration streams remain fixed.

All four installations ran solution/solve.sh in fresh ARM64 Docker containers. The two runs for each draw matched exactly on all recorded numerical accuracy metrics, including full-precision route and pooled scores. The inference clock covers process launch and pipe round trips. Each time factor uses the smallest of 420 divided by inference time and 550 or 600 divided by total verifier time.

| Run | Checks | Reward | Inference s | Verifier s | Worker MiB | Cgroup MiB | Time factor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev1 | 163/163 | 1.0 | 32.618 | 41.351 | 676.81 | 829.90 | 12.88× |
| dev2 | 163/163 | 1.0 | 29.557 | 38.575 | 675.95 | 824.65 | 14.21× |
| fresh1 | 163/163 | 1.0 | 34.371 | 42.558 | 677.07 | 827.63 | 12.22× |
| fresh2 | 163/163 | 1.0 | 31.892 | 39.146 | 678.01 | 834.01 | 13.17× |

Maximum path error was 5.96e-07. Maximum small-stream posterior or forecast error was 3.66e-15.

| Pooled axis | Cap | Dev | Holdout |
| --- | --- | --- | --- |
| Lead | 0.125233 | 0.102767018 | 0.103145555 |
| Target | 0.324047 | 0.265974243 | 0.266220279 |
| Energy | 0.047616 | 0.038959896 | 0.039256783 |
| Charge | 0.088789 | 0.072582266 | 0.073361733 |
| Joint | 1.094072 | 0.898163762 | 0.902143157 |
| Forecast | 0.101256 | 0.082831205 | 0.083444045 |

Each cell below gives development / holdout headroom in percent, computed as 100 × (1 − score / cap). The observed range over all 78 mandatory ceilings was 16.310% to 22.913%.

| Route | Lead | Target | Energy | Charge | Joint | Forecast |
| --- | --- | --- | --- | --- | --- | --- |
| P→E | 19.30 / 19.22 | 19.69 / 19.45 | 18.53 / 18.26 | 19.89 / 21.54 | 18.86 / 20.41 | 19.95 / 19.65 |
| E→P | 19.29 / 18.29 | 19.59 / 19.22 | 19.65 / 17.78 | 19.13 / 20.79 | 18.93 / 19.83 | 20.16 / 18.43 |
| PE→B | 20.22 / 20.81 | 19.31 / 19.65 | 20.56 / 22.31 | 20.19 / 22.03 | 20.99 / 22.91 | 20.15 / 21.72 |
| B→E | 19.74 / 19.66 | 19.31 / 20.11 | 19.13 / 19.47 | 19.39 / 20.50 | 20.00 / 19.99 | 20.10 / 17.66 |
| BE→P | 17.80 / 19.63 | 19.16 / 19.51 | 16.67 / 20.96 | 16.76 / 18.52 | 16.73 / 20.61 | 18.45 / 21.45 |
| E→B | 19.61 / 19.43 | 19.52 / 19.16 | 20.11 / 18.98 | 19.39 / 17.17 | 19.90 / 16.66 | 20.16 / 18.06 |
| PE→E | 18.63 / 20.18 | 19.37 / 19.53 | 19.15 / 20.94 | 20.30 / 16.39 | 19.74 / 18.11 | 18.77 / 21.87 |
| B→B | 19.98 / 19.10 | 19.58 / 19.70 | 20.08 / 18.27 | 20.03 / 18.73 | 19.32 / 18.68 | 19.69 / 19.65 |
| PBE→P | 19.54 / 16.55 | 19.52 / 19.07 | 18.85 / 18.63 | 19.07 / 17.87 | 19.13 / 17.84 | 19.86 / 16.39 |
| PBE→B | 20.31 / 19.37 | 19.74 / 19.91 | 21.17 / 19.50 | 21.48 / 19.92 | 20.44 / 19.40 | 19.66 / 20.02 |
| P→P | 20.03 / 18.46 | 19.88 / 19.02 | 20.29 / 17.70 | 20.75 / 16.31 | 20.22 / 17.91 | 20.04 / 17.84 |
| PBE→E | 19.95 / 19.77 | 19.55 / 18.91 | 18.74 / 21.08 | 19.72 / 19.44 | 18.12 / 21.00 | 19.78 / 19.69 |
| Pooled | 17.94 / 17.64 | 17.92 / 17.85 | 18.18 / 17.56 | 18.25 / 17.38 | 17.91 / 17.54 | 18.20 / 17.59 |

## Discrimination

recover_winner.py extracted step 12 and applied trajectory patches 11, 22 and 23 to the archived starter and telemetry source. The patches, source files and hashes are in a-controls/r1_winner. No adapter or edits were applied. The recovered engine passed the archived verifier with 163/163 and matched all 78 scores in the original Harbor results exactly. See logs/archive.log. With the same interface on Round 2 it passed 43/43 integrity, 25/25 waveform and 8/8 causal checks, then missed six exact probability checks, 60 route caps and five pooled caps. Target passed across routes. The remaining five losses failed on every route.

The strong baseline keeps the upgraded physical model, exact within-frame update and full forecast. It compresses the carried state to the product of two marginals, one over preset, contact, age and morphology, the other over backlog, probe, charge and latch. The decoupled receiver assumes a quiet supply with no pickup or retry effect. The two-step control extrapolates the exact probability of loss within two beats over five equal intervals. The no-reserve control uses ordinary service throughout its ten-beat forecast. Both preserve the full live filter. The standalone bypass uses linear interpolation or a condition mean and the upgraded receiver. Nop leaves the stub untouched.

| Control | Reward | Passed | Routes missed | Route caps missed | Pooled misses |
| --- | --- | --- | --- | --- | --- |
| r1_winner | 0.0 | 92/163 | 12 | 60 | Lead, Energy, Charge, Joint, Forecast |
| strong_competent_baseline | 0.0 | 150/163 | 4 | 6 | Joint |
| decoupled_or_static | 0.0 | 132/163 | 12 | 23 | Joint, Forecast |
| two_step | 0.0 | 144/163 | 12 | 12 | Forecast |
| no_reserve | 0.0 | 146/163 | 10 | 10 | Forecast |
| standalone_bypass | 0.0 | 61/163 | 12 | 53 | Lead, Energy, Charge, Joint, Forecast |
| nop | 0.0 | 3/4 | – | – | starter exception |
| strong_fresh | 0.0 | 146/163 | 6 | 10 | Joint |

strong_competent_baseline missed B→E (Charge, Joint), BE→P (Charge, Joint), B→B (Joint), PBE→E (Joint).

strong_fresh missed BE→P (Charge, Joint), E→B (Joint), PE→E (Charge, Joint), B→B (Charge, Joint), P→P (Joint), PBE→E (Charge, Joint).

The last row repeats the strong control on the held-out draw. All other controls use the final development draw. For per-case results see logs/NAME.log. The earlier winner_pre.log is a preliminary run with the same unit placeholders used in initial score collection.

## Handoff

PUBLIC-HANDOFF.md lists the nine public file digests. audit.py verifies the original license, disallowed provenance markers, file types, syntax, 78 matching limits and six strictly tighter pools. Prior Role A files are under r1. Prior B and C reports are historical. The current result is Role A development verification only.

From this private authoring directory, use `bash check.sh build`, then `bash check.sh oracle dev`, `bash check.sh oracle fresh`, `bash check.sh oracle check` or `bash check.sh NAME` for a control. Use `bash check.sh r1_winner archive` for the positive replay. Tests use the fixed two-CPU launch flags, one numerical thread inside the verifier and automatic container cleanup. The temporary image tag is listed in A-STATUS.json.
