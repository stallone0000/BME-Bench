# Role C independent audit

**ready_for_luna · 96/100 · No open defects**

The replacement nop trial resolves B1. The starter now returns centered green traces, zero logits and a tissue average. It completes every numerical check. I verified the saved jobs without rerunning Harbor. The public handoff and frozen verifier SHA-256 manifests both match the current files.

## 1. Paper and implementation

- The local links resolve. The PDF parses as 14 pages and the text contains 78,363 characters. The title and authors match the manuscript. The seed and repository citation agree on IEEE JBHI, 2025, DOI 10.1109/JBHI.2025.3540134.
- The clean checkout has origin https://github.com/xjtucsy/codephys and HEAD 2a2e5cb09f864aed2c0345a438bd989ca146e3af, exactly the seed pin. Its README links the paper.
- PROVENANCE.md maps III.A, equations (1)–(6), to archs/code_rppgnet.py and III.B.1, equation (7), to archs/physnet_divided.py and codephys_trainer.py. I compared the sources. EmbedLayer, Encoder and Decoder have identical Python syntax trees. The adapted spatial module retains mean/max pooling, convolution and sigmoid. Its single-plane calibration simplifies the gate. The temporal path still requires stride-four encoding, nearest-code substitution and learned decoding.
- The protected parent recomputes the map, verifies the worker's gain and decodes both the estimated and clean pulses. The calibrated 16-dimensional tokens and synthetic tile inputs are benchmark adaptations. The task exercises a real rPPG processing chain without claiming patient validation or full video training.

## 2. Anonymity and execution

- Case-insensitive byte scan across the task including both calibration files found none of the listed private identifiers, paths or mirrors. Public source and document review found no title, author attribution, venue, publication identifiers or repository URLs. No root README exists. Metadata sets author_name to BME-Bench and has no verifier.environment table.
- Docker inspection confirms bmebench-base-neuro-signal:arm64 is arm64 with default root. No downloads, extra packages or GPU are needed. The verifier drops privileges for inference. Fixed seeds, evaluation mode and single-thread numerical settings support offline reproducibility.
- The container allocation is 4096 MB. The verifier separately monitors aggregate parent and worker RSS against 3 GiB every 50 ms. Both recorded peaks are below 1.1 GiB with zero VRAM. Sampling cannot certify instantaneous peaks. The 500 s inference and 600 s verification budgets are generous and speed does not affect numerical scoring.
- solve.sh installs the helper and edits only the two allowed bodies. reconstruction.py separates optical densities, estimates lighting and tile response, fits varying pulse phase through persistence and evaluates timing corrections through the public codec. No test access, stored answers or hidden target keys were found.

## 3. Native Harbor receipts

I checked both job locks, job and trial results, verifier/reward.txt and verifier/results.json under synth/b-verify-jobs for the task's oracle and nop jobs. Both locks report Harbor 0.28.0 and the same task digest, 1bcffb79209d09af5099d9d44090282c6b3ed4ee35fc971247420e4cae5d63f3. Both jobs have zero errors. Each trial has null exception_info, valid reward and agreement between the result and reward file.

| Trial suffix | Reward | Clips | Pass | Fail | Worker seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle dFTkEgv | 1.0 | 36 | 214 | 0 | 6.315 | 1,111,904 |
| nop wL2MUdW | 0.0 | 36 | 77 | 137 | 3.416 | 1,055,848 |

Each receipt contains 214 distinct checks. Four protected-file checks and inference precede 12 regimes of 17 checks each and five pooled checks. I recalculated all 209 numerical pass flags per trial from the recorded values and ceilings. Nop's cases also match the independent Docker control exactly.

## 4. Fairness and ground truth

The public contract specifies the clock, grid, color order, absorption sign and units, reference mask, persistence through missing frames, output shapes, dtypes, ranges, fixed readouts, aggregation and inclusive limits. The acquisition model leaves nuisance estimation and waveform reconstruction to the solver. The inverse problem couples spatial interference, missing samples and discrete decoding. There is no exact-output recipe or convex certificate.

1. In tests/score.py the seven 120-frame windows start at 0 through 180 in steps of 30. Mean subtraction precedes Hann weighting and the 18,000-point FFT. The slice includes bins 400 and 1800. The omitted index offset cancels in differences. The conversion is 0.1 bpm per bin. The individual maximum permits equality at 0.5 bpm.
2. tests/grade.py uses the same protected codec for both index sequences. The token denominator is the population standard deviation of the entire float64 bank. Wave and slope use the clean pulse directly, with 299 forward differences and no alignment.
3. The map RMS uses 48 tissue sites. Taking peak error on those sites also gives the all-site maximum because both maps are exactly zero on references. Persistence precedes frame removal in tests/clips.py, and all 300 target samples remain scored.

All five pooled, five regime and four individual ceilings match the tables. Minimum oracle headroom across all numerical checks was **22.55%** using (ceiling − value) / ceiling, at chirp/1/amplitude with 1.8588003655 against 2.40. This exceeds 15%.

## 5. Discrimination

I checked B-REPORT.md against b-controls/current results and the classical estimator. Standalone replacement scored 0.0 during protected-source validation. Static scored 0.0 with 149 failures. The strong control screens reflections, separates RGB directions, fits quadratic illumination and a rank-one tissue signal, corrects persistence and smooths. It scored 0.0 with 16 failures across color motion, combined stress, glare, reference shadow, respiration, slow rhythm and weak tiles, plus pooled failures. Its glare/0/peak_map was 1.57515 against 0.55.

The previous winning classical strategy scored 0.0 with 20 failures across seven regimes plus pooled checks. The separate archived full oracle with specialized timing search passed 214/214. The suite distinguishes the prior winning heuristic but does not reproduce every historical oracle failure. This and sampled memory measurement limit the strength of the evidence without leaving an unmet gate.
