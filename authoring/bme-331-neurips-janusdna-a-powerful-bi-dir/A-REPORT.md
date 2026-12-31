# Round 0 engineering report

## Scope and source execution

This task adapts the all-token inference objective to synthetic fluorescence quality control. The paper's training experiments are outside scope. The fixed core uses the original visibility branches, head layout and tensor repositioning from the pinned repository. See PROVENANCE.md for line numbers. Fixed positional attention is evaluated densely on ARM64 CPU. No weights, CUDA slot, external dataset or network access are needed.

The only submitted inputs to scoring are two inclusive directional streams. A separate process receives NumPy input arrays and returns bounded float32 tensors. The evaluator validates the original model prefix by SHA-256 and executes that prefix separately to compute the joint logits, so an alternate decoder in the submission cannot replace it. Audit probes repeatability, changes at the first, last and internal cycles, and separation of batched reads. These are empirical tests of the contract, not a formal proof of causality or a security sandbox. A separate alignment check in a-controls/alignment.py compares every position against a direct sum over eligible states at five lengths.

## Physical and statistical model

Each run supplies 384 independently labelled standards and 512 unknown synthetic molecules. Panel rows share an ancestral sequence. The physical base depends on template identity and phase, with a real base on each flank. Break flags are imperfect. A phase change alters panel indexing, a wrong incorporation changes only the fluorescent colour, and interfering dye superposes another spectrum across an entire tract. Burst dropouts remove measurements while the latent states evolve. All 12 regimes use these effects in combination.

| Index | Principal stress |
|---|---|
|0|Mixed errors and intermittent missing cycles|
|1|Closely related copies and frequent template changes|
|2|High phase turnover and high panel divergence|
|3|Short contamination tracts and weaker bleed|
|4|Extended dropout bursts|
|5|Frequent colour substitutions and strong contamination|
|6|Large read noise on a homologous panel|
|7|Dominant stray light|
|8|Both source and phase turnover on similar templates|
|9|Rapid mosaic changes and incorporation errors|
|10|Combined dropout, phase and contamination turnover|
|11|Joint noise, weak bleed and frequent changes|

The oracle learns flag-dependent turnover, destination frequencies and initial priors from standards. It fits a shared colour-confusion mixture with dye-specific spectra and a pooled detector variance. Two factorized scans propagate all 120 joint hypotheses. The left stream carries the prior except at the leading endpoint. The right stream carries likelihoods. Each stream compensates distance weighting using only its allowed history. The shared attention layer combines them at the withheld cycle and the evaluator marginalizes all hypotheses consistent with each truth event. The model trades clean false positives against dye misses, while an alternative template, a shifted cycle or optical corruption can explain the same apparent mismatch.

## Calibration and repeatability

Every entry is a loss in nats. Margin is 100 × (limit − loss) / limit. The mean gives each regime equal weight and the maximum enforces the per-regime ceiling. Streams use the same 12 instruments and independently generated panels, standards, hidden paths, substitutions, noise and missingness. The primary suite uses stream 0. Stream 1 was a calibration probe. Stream 2 exposed 14.54% margin at the original clean maximum of 0.095. Only that limit changed, to 0.098. The final independent check uses stream 3, reserved until after this change. The private fresh.py differs from tests/grade.py only in the stream index.

| Scope | Axis | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| Mean | Template | 0.327 | 0.2618718 | 19.92% | 0.2524977 | 22.78% |
| Mean | Phase | 0.156 | 0.1245957 | 20.13% | 0.1248425 | 19.97% |
| Mean | Clean path | 0.057 | 0.0455856 | 20.03% | 0.0459078 | 19.46% |
| Mean | Stray dye | 0.0655 | 0.0523589 | 20.06% | 0.0515237 | 21.34% |
| Mean | Nucleotide | 0.234 | 0.1870665 | 20.06% | 0.1845650 | 21.13% |
| Maximum | Template | 0.648 | 0.5184352 | 19.99% | 0.4962705 | 23.42% |
| Maximum | Phase | 0.251 | 0.2004970 | 20.12% | 0.1976442 | 21.26% |
| Maximum | Clean path | 0.098 | 0.0763032 | 22.14% | 0.0794196 | 18.96% |
| Maximum | Stray dye | 0.116 | 0.0956018 | 17.58% | 0.0890036 | 23.27% |
| Maximum | Nucleotide | 0.328 | 0.2623549 | 20.01% | 0.2601578 | 20.68% |

Both runs per suite had identical unrounded per-regime scores. Hard checks are pass/fail with no numerical headroom. All four passed schema, finite range, directional and batch isolation probes, prefix integrity and 12 of 12 regime locks.

| Run | Reward | Seconds | Peak GiB | 600 s / time |
|---|---:|---:|---:|---:|
| oracle-final1 | 1.0 | 28.521 | 1.156 | 21.0× |
| oracle-final2 | 1.0 | 26.839 | 1.156 | 22.4× |
| oracle-stress3a | 1.0 | 34.006 | 1.155 | 17.6× |
| oracle-stress3b | 1.0 | 29.136 | 1.154 | 20.6× |

Times include verifier startup and imports, measured around tests/test.sh. Peaks are container cgroup memory. The internal timeout is 560 s. Docker used the required dev tag, two CPUs, two threads per library, 3 GiB memory and swap ceiling, no networking and automatic removal. See results/ for raw logs.

## Mechanical controls

The bypass adds a working independent predictor while leaving the starter untouched. The static control combines separate spectral discriminants with exponentially discounted evidence for one local alignment. The strong baseline shares the oracle's full joint scans, fitted transition matrices, endpoint handling and attention compensation. It models each base and contamination class by a fitted full-covariance Gaussian with diagonal regularization and a broad robust tail. This is a substantial classical solver. Its error is most pronounced when a distinct wrong colour looks like persistent contamination.

| Control | Reward | Regimes exceeding any cap | Regimes exceeding ≥2 caps | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|
| nop | 0.0 | encoder missing | n/a | 7.665 | 0.579 |
| standalone_bypass | 0.0 | encoder missing | n/a | 6.387 | 0.579 |
| decoupled_or_static | 0.0 | 12 | 12 | 15.268 | 1.156 |
| strong_competent_baseline | 0.0 | 11 | 4 | 34.879 | 1.177 |

### Strong baseline losses

| Run | Template | Phase | Clean path | Stray dye | Nucleotide | Exceeded limits |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.2677067 | 0.1211930 | 0.1974466 | 0.0355469 | 0.1983166 | Clean path |
| 1 | 0.6808625 | 0.1494581 | 0.2633528 | 0.0595939 | 0.2832030 | Template, Clean path |
| 2 | 0.2645589 | 0.2643741 | 0.3403890 | 0.0285520 | 0.2961200 | Phase, Clean path |
| 3 | 0.2599445 | 0.0828368 | 0.1588599 | 0.1126463 | 0.1589826 | Clean path |
| 4 | 0.2278463 | 0.1540307 | 0.2170471 | 0.0459666 | 0.2074595 | Clean path |
| 5 | 0.4208957 | 0.2640724 | 0.4229247 | 0.0274906 | 0.3494536 | Phase, Clean path, Nucleotide |
| 6 | 0.2915104 | 0.1415067 | 0.1488094 | 0.0530993 | 0.1964406 | Clean path |
| 7 | 0.4180318 | 0.1514715 | 0.7913884 | 0.0536969 | 0.2652195 | Clean path |
| 8 | 0.4464165 | 0.1982341 | 0.0907334 | 0.0351940 | 0.2732728 | none |
| 9 | 0.5147957 | 0.1964644 | 0.3676915 | 0.0339868 | 0.3537290 | Clean path, Nucleotide |
| 10 | 0.3256689 | 0.2026070 | 0.4299927 | 0.0844971 | 0.2538172 | Clean path |
| 11 | 0.4285188 | 0.2062114 | 0.1839695 | 0.0802271 | 0.3072792 | Clean path |
| Mean | 0.3788964 | 0.1777050 | 0.3010504 | 0.0542081 | 0.2619411 | Template, Phase, Clean path, Nucleotide |

This establishes discrimination against these implementations. No frontier model trial was run. These synthetic results do not estimate clinical performance.
