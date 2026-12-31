# Round 1 engineering report

## Task and provenance

One offline wrist signal recovery task, T08_BSWS, neuro-signal, CPU on linux/arm64. The target is a signed, sample-aligned physical waveform underlying a simulated rig. There are no patient outcome labels. The supplied brief, contract, configuration and environment are the entire day-one surface. The three recordings have different clocks. The activity IDs, sampling rates, magnitude channel, bandpass and horizontal feature fusion come from the upstream workflow. PROVENANCE.md records the source mapping and distinctions between the study and the phantom.

The source revision is c2971614e9f8d275c1ca7a06900451be3cd19595. The syntax trees of butter_bandpass, butter_bandpass_filter, autocorr and merge_horizontal match upstream. The MIT notice matches byte for byte. The original runner and signal kernels, both starter modules and the shape-only smoke input are unchanged from Round 0. The audit in audit.py checks packaging, public hashes, source attribution, paths and mirror leaks. The public handoff carries the hashes. Private scalar comparisons using the supplied kernels on both sampling rates and all four regimes agree with the independent vectorized reader to within 2.7e-15. See r1/source.log and r1/scalar.log.

## What changed

An activity-wide vibration direction was a usable shortcut. The new rig rotates its contact axis continuously and changes grip rapidly twice. The vibration sweeps across the tremor band and its co-directed harmonic intermittently disappears. Load shifts the tremor frequency independently. We retain tilt, harmonic motion, sensor bias, quantization, broadband noise, shocks, ringing and intermittent elliptical tremor. The four combined acquisition conditions emphasize regripping, harmonic interruptions during weak tremor, contact under vigorous motion and a combination of disruptions with faster ramps. Each has 128 subjects at each rate. The 1,024 triplets give 82,944 scored windows per complete run.

The five readouts now have separate pooled and regime limits. Keeping per-axis spectra exposes spatial errors hidden by summing power over axes. Autocorrelation targets low-intensity and transition windows. Extending a gate can preserve transitions but leaks vibration into quiet periods. Suppressing ambiguous directions reduces leakage at the cost of active amplitude and spectral fidelity. A phase error can preserve those features and still lose on signed vector distance. The 304 MiB total peak RSS budget includes the reader and the largest child peak. The verifier allowance is 900 s for the expanded workload. These are offline engineering constraints. Future samples within the triplet are permitted.

## Reference implementation

The installer extends the existing extractor and appends reconstruction to the loader while keeping its aligned horizontal merge. The extractor uses broadband energy to discount contacts and smooths confidence-weighted second-harmonic spatial projectors at two time scales. The loader fits a robust subject line to local plane constraints, regularizes each task toward that line and computes a moving oblique projection. Capped cross-task spectral votes and the merged feature row determine a common frequency prior. Local detuning and support over the bout control the reconstruction. The filter delay remains in the signal, and the estimate returns to the device grid. All input information comes from the ordinary runner.

## Controls and reproducibility

The winning agent's final workspace was reconstructed from all 16 file-editing commands in the archived successful trial. r1/replay_audit.py compares those commands with agent/codex.txt, checks the intermediate 280-line loader excerpt from item 82 and replays the edits in a temporary directory. Only diagnostic runs were dropped and scratch copies relocated. Item 71 wrote the edit before its smoke failure and item 73 corrected it. No solver adaptation was necessary. The files in a-controls/r0_winner match replay byte for byte. See r1/winner.sha256, replay.log and HARBOR-SOL62M-R0.json.

The upgraded baseline tracks the overtone axis with overlapping local covariances, interpolates sign-consistent directions, solves for a common tremor line and uses oblique projection with a pooled frequency prior and dynamic programming ridge tracker. The decoupled control uses a local bandpass, PCA and amplitude gate. The bypass runs the full reference algorithm through replacement imports in the runner. Its numerical output isolates enforcement of the integration path. The untouched starter reaches the unimplemented reconstruction method. These checks enforce the expected workflow inside a shared container. These checks assume an honest container environment.

| Run | Reward | Checks passed | Regimes failed | E | Q | A | C | P | s | MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle_dev | 1.0 | 21/21 | 0 | 0.042870 | 0.016797 | 0.028990 | 0.025575 | 0.037185 | 64.78 | 248.5 |
| oracle_dev_repeat | 1.0 | 21/21 | 0 | 0.042870 | 0.016797 | 0.028990 | 0.025575 | 0.037185 | 71.15 | 246.4 |
| oracle_blind | 1.0 | 21/21 | 0 | 0.042928 | 0.017454 | 0.029278 | 0.025761 | 0.037389 | 124.50 | 248.8 |
| oracle_blind_repeat | 1.0 | 21/21 | 0 | 0.042928 | 0.017454 | 0.029278 | 0.025761 | 0.037389 | 147.71 | 248.6 |
| oracle_blind2 | 1.0 | 21/21 | 0 | 0.043283 | 0.017159 | 0.029711 | 0.025691 | 0.037681 | 140.00 | 247.9 |
| oracle_blind2_repeat | 1.0 | 21/21 | 0 | 0.043283 | 0.017159 | 0.029711 | 0.025691 | 0.037681 | 148.34 | 249.0 |
| oracle_blind3 | 1.0 | 21/21 | 0 | 0.043116 | 0.017118 | 0.028959 | 0.026057 | 0.037331 | 138.21 | 249.2 |
| oracle_blind3_repeat | 1.0 | 21/21 | 0 | 0.043116 | 0.017118 | 0.028959 | 0.026057 | 0.037331 | 143.66 | 248.1 |
| r0_winner | 0.0 | 12/21 | 4 | 0.188503 | 0.142976 | 0.109379 | 0.116675 | 0.181733 | 403.41 | 233.2 |
| strong_competent_baseline | 0.0 | 13/21 | 4 | 0.056472 | 0.030297 | 0.037476 | 0.030963 | 0.052462 | 100.63 | 245.9 |
| decoupled_or_static | 0.0 | 12/21 | 4 | 0.292179 | 0.283850 | 0.107061 | 0.201643 | 0.274092 | 62.34 | 211.0 |
| standalone_bypass | 0.0 | 18/21 | 0 | 0.042870 | 0.016797 | 0.028990 | 0.025575 | 0.037185 | 89.37 | 246.5 |
| nop | 0.0 | 3/12 | — | — | — | — | — | — | 8.74 | 233.5 |

The recovered winner failed all 25 limits. The upgraded baseline missed at least one limit in each regime. Each algorithm passed the integration, boundary and resource checks. The following counts compare raw per-regime errors against the public limits.

| Control | Set | E | Q | A | C | P | Missed limits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r0_winner | Pooled | 0.188503 | 0.142976 | 0.109379 | 0.116675 | 0.181733 | 5 |
| r0_winner | Regrip | 0.243714 | 0.198703 | 0.141703 | 0.156420 | 0.236106 | 5 |
| r0_winner | Interruption | 0.196622 | 0.155984 | 0.120802 | 0.122314 | 0.191759 | 5 |
| r0_winner | Contact | 0.158709 | 0.111971 | 0.092204 | 0.092368 | 0.152816 | 5 |
| r0_winner | Combined | 0.154967 | 0.103506 | 0.084963 | 0.090195 | 0.146249 | 5 |
| strong_competent_baseline | Pooled | 0.056472 | 0.030297 | 0.037476 | 0.030963 | 0.052462 | 4 |
| strong_competent_baseline | Regrip | 0.046536 | 0.024957 | 0.031513 | 0.026444 | 0.043274 | 5 |
| strong_competent_baseline | Interruption | 0.053821 | 0.033562 | 0.036454 | 0.029827 | 0.051027 | 3 |
| strong_competent_baseline | Contact | 0.059919 | 0.033605 | 0.040289 | 0.033262 | 0.056261 | 4 |
| strong_competent_baseline | Combined | 0.065611 | 0.028969 | 0.041367 | 0.035294 | 0.059285 | 4 |

## Margin audit

Each cell reports the measured error in m/s² followed by 100 × (1 − error / limit). Each row contains five independent decisions. The oracle repeats have identical numeric readouts. The verifier additionally requires cross-process and intervening-call agreement to absolute tolerance 1e-12.

| Suite | Set | E | Q | A | C | P |
| --- | --- | --- | --- | --- | --- | --- |
| oracle_dev | Pooled | 0.042870 (19.57%) | 0.016797 (19.63%) | 0.028990 (19.47%) | 0.025575 (19.06%) | 0.037185 (19.51%) |
| oracle_dev | Regrip | 0.035946 (19.22%) | 0.014244 (16.70%) | 0.024588 (19.38%) | 0.021047 (18.74%) | 0.030960 (19.17%) |
| oracle_dev | Interruption | 0.039446 (19.66%) | 0.017699 (23.38%) | 0.030137 (19.20%) | 0.024842 (19.08%) | 0.035562 (19.72%) |
| oracle_dev | Contact | 0.044517 (19.64%) | 0.018182 (18.10%) | 0.031549 (20.93%) | 0.027269 (19.32%) | 0.039163 (19.58%) |
| oracle_dev | Combined | 0.051571 (19.42%) | 0.017061 (16.78%) | 0.029737 (21.75%) | 0.029964 (19.23%) | 0.043054 (19.37%) |
| oracle_blind | Pooled | 0.042928 (19.46%) | 0.017454 (16.49%) | 0.029278 (18.67%) | 0.025761 (18.48%) | 0.037389 (19.07%) |
| oracle_blind | Regrip | 0.035437 (20.37%) | 0.013557 (20.72%) | 0.024346 (20.18%) | 0.021367 (17.50%) | 0.030453 (20.49%) |
| oracle_blind | Interruption | 0.039151 (20.26%) | 0.019897 (13.87%) | 0.028789 (22.82%) | 0.024287 (20.89%) | 0.035370 (20.16%) |
| oracle_blind | Contact | 0.045581 (17.72%) | 0.019153 (13.73%) | 0.033048 (17.17%) | 0.027643 (18.22%) | 0.040376 (17.09%) |
| oracle_blind | Combined | 0.051542 (19.47%) | 0.017176 (16.22%) | 0.030793 (18.97%) | 0.030975 (16.51%) | 0.043356 (18.81%) |
| oracle_blind2 | Pooled | 0.043283 (18.79%) | 0.017159 (17.90%) | 0.029711 (17.47%) | 0.025691 (18.70%) | 0.037681 (18.44%) |
| oracle_blind2 | Regrip | 0.036228 (18.59%) | 0.014315 (16.29%) | 0.025314 (17.00%) | 0.021161 (18.30%) | 0.031324 (18.21%) |
| oracle_blind2 | Interruption | 0.039844 (18.85%) | 0.019257 (16.64%) | 0.029545 (20.79%) | 0.025729 (16.19%) | 0.035889 (18.99%) |
| oracle_blind2 | Contact | 0.045712 (17.49%) | 0.018661 (15.94%) | 0.033299 (16.54%) | 0.026970 (20.21%) | 0.040590 (16.65%) |
| oracle_blind2 | Combined | 0.051350 (19.77%) | 0.016350 (20.25%) | 0.030643 (19.36%) | 0.029563 (20.32%) | 0.042919 (19.63%) |
| oracle_blind3 | Pooled | 0.043116 (19.11%) | 0.017118 (18.10%) | 0.028959 (19.56%) | 0.026057 (17.54%) | 0.037331 (19.20%) |
| oracle_blind3 | Regrip | 0.036028 (19.04%) | 0.013459 (21.29%) | 0.024508 (19.64%) | 0.022120 (14.59%) | 0.030848 (19.46%) |
| oracle_blind3 | Interruption | 0.039590 (19.37%) | 0.019644 (14.96%) | 0.029137 (21.88%) | 0.025177 (17.99%) | 0.035622 (19.59%) |
| oracle_blind3 | Contact | 0.044648 (19.41%) | 0.018712 (15.71%) | 0.031883 (20.09%) | 0.027606 (18.33%) | 0.039478 (18.94%) |
| oracle_blind3 | Combined | 0.052198 (18.44%) | 0.016593 (19.06%) | 0.030243 (20.41%) | 0.030286 (18.37%) | 0.043377 (18.77%) |

| Validation | Set | E | Q | A | C | P |
| --- | --- | --- | --- | --- | --- | --- |
| All held-out windows | Pooled | 0.043109 (19.12%) | 0.017244 (17.49%) | 0.029315 (18.57%) | 0.025836 (18.24%) | 0.037467 (18.90%) |
| All held-out windows | Regrip | 0.035898 (19.33%) | 0.013778 (19.43%) | 0.024722 (18.94%) | 0.021551 (16.79%) | 0.030875 (19.39%) |
| All held-out windows | Interruption | 0.039528 (19.49%) | 0.019600 (15.15%) | 0.029157 (21.83%) | 0.025069 (18.34%) | 0.035627 (19.58%) |
| All held-out windows | Contact | 0.045314 (18.21%) | 0.018840 (15.13%) | 0.032743 (17.94%) | 0.027404 (18.92%) | 0.040148 (17.56%) |
| All held-out windows | Combined | 0.051697 (19.22%) | 0.016706 (18.51%) | 0.030559 (19.58%) | 0.030279 (18.38%) | 0.043217 (19.07%) |

Development and validation across all held-out windows give 50 margins spanning 15.133% to 23.382%. The independent batches are also evaluated separately. Combined means weight each metric by the eligible count in that batch, exactly as for the main reader. The full range across individual runs including development was 13.727% to 23.382%. The individual exceptions to the 15–24% authoring target were oracle_blind Interruption Q 13.867%, oracle_blind Contact Q 13.727%, oracle_blind3 Regrip C 14.594%, oracle_blind3 Interruption Q 14.963%.

The maximum sample norm was 1.6500 m/s² against 2.0 (17.50% margin). Worst peak RSS was 249.15 MiB against 304 (18.04% margin). The slowest oracle verifier took 148.34 s, giving 6.07× against 900 s.

## Calibration record

The initial pilot of 128 triplets per regime passed the binary reward on its development and test draws. Quiet leakage had only 9.0% margin in one regime. Both pilot draws became development data for the expanded 256-triplet regimes. The subsequent calibration run in r1/expanded exposed 13.48% margin for quiet leakage during interruptions. The corresponding ceiling changed from 0.0224 to 0.0231. With that limit fixed, the next draw in r1/gate exposed 13.44% margin there. At that point we raised the gate floor to reduce leakage. These preliminary runs are excluded from the final validation claim. Settings are fixed across all people, rates and regimes.

The next four calibration suites with bases 127900000, 2227117942, 2506359633 and 3574114140 exposed quiet margins up to 25.34% and an active margin of 14.89%. We reduced three quiet ceilings and raised two active ceilings. r1/tight.py records the changes. The pooled limits, sources and reconstruction stayed fixed. r1/verify_release.py recomputes every margin from the four archived workloads with the release table. Those 100 calibration measurements span 15.81–23.55%. These measurements belong to the earlier gate.

With those limits frozen, the previous gate passed three additional 1,024-triplet trials, yet had 13.24–28.44% margins across conditions. For traceability the original measurement files are in release_validation, release_v2 and release_v3. Those workloads became calibration evidence. The final reconstruction adjusts its gate per recording using the background level, bout contrast and uncertainty in the overtone direction. The reference implementation has no access to regime membership or seeds. The controls use the identical release verifier throughout. The standalone control was rerun with the final algorithm.

Development starts at seed base 127900000. The final validation uses independent bases [9018218910, 20080906144, 30095213247]. Each batch doubles the official sample count to 512 triplets per regime (2,048 total, 165,888 windows). The first batch passed all limits but had two quiet margins below 15%. Two additional bases were drawn together to improve the precision of the conditional means. We included every batch and retained the same oracle and limits. The three r1/blind directories differ from the official verifier only in the base, sample count and related comment. All limits are identical. Each consecutive block of 128 people alternates the two rates. The release hashes in r1/freeze.sha256 precede the draw. The repeats use the exact same workloads. These finite tests cannot guarantee identical margins on arbitrary future draws.

## Reproduction

Run r1/reproduce from the authoring directory. It builds the required ARM64 tag, checks the replay and readouts, executes the complete main-container test script for all four oracle pairs and the five controls, checks results and removes the image. All runs use two CPU cores, four thread environment variables set to two, automatic removal, a named cleanup trap, no network and the task memory allocation. These are direct Docker runs. Independent blind verification is left to Role B.

Evidence lives under r1/<run>/results.json, reward.txt and run.log. Control evidence directories use the release_ prefix. The r0_winner evidence directory is release_winner. The exact controls live under a-controls/. The private validation script is r1/verify_release.py. The original trial, historical reviews and the archived easy task remain separate.
