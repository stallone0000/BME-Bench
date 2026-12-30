# Role C independent audit, round 1

**ready_for_luna · 100/100 · No blocking or other observed defects**

Task `bme-127-npjdigitalme-bridging-data-gaps-of`. I inspected the current task, source checkout, paper, frozen verifier and saved run artifacts. No Harbor rerun was needed.

## 1. Paper and official code (20/20)

- The seed and upstream README citation agree on 2026 and npj Digital Medicine. The supplied full text is the July 2025 preprint, arXiv 2507.06432v1. The cache links resolve. pdfinfo parsed 23 pages and paper.txt contains 95,462 characters. The paper's Code Availability statement points to the checkout origin, JasonZuu/KnowRare. Git reports a clean tree at the exact seed SHA `d81f4c80922233823e64125b2547646952e155bd`.
- PROVENANCE.md connects Methods equations 5–6 to graph-based source selection, 7–8 and Algorithm 1 to the LSTM and next-hour decoder, and 9–12 to the conditional discriminator and alternating updates in run_fn/knowrare.py. The LSTM, decoder, discriminator, Tucker model and dataset sampler match the checkout byte for byte.
- The benchmark supplies synthetic vectors and stays. It exercises source ranking and the recurrent adaptation path. It does not train the knowledge graph or reproduce clinical outcomes. Four-epoch compression and the scoring tolerances are disclosed benchmark extensions.

## 2. Anonymity and package integrity (20/20)

- No title, paper authors, method branding, venue, DOI, preprint identifiers or repository links found in instruction.md or the complete image context, including the license. No task-root README exists. The whole task tree was clean for the specified usernames, host, group, private root and mirror patterns.
- task.toml names BME-Bench and has no verifier environment section. The public handoff hashes, all six verifier freeze hashes and all twelve protected-file hashes match.

## 3. Engineering and resources (20/20)

- The actual upstream encoder processes 24 hourly bins and demographics. The verifier differentiates next-hour forecasts, mortality and domain losses and advances two Adam optimizers. Selecting a shared discrete support with changing weights across four checkpoints requires more than solving the continuous problem on fixed stays. The contract defines the objective without prescribing the support search.
- solve.sh installs two Python extensions only. They compute responses, simulate updates on copied models and optimize support and weights from supplied data. No test access, saved answers or hidden-case lookup found.
- Docker inspection confirmed arm64 and inherited root for bmebench-base-neuro-signal:arm64. This CPU adaptation requests zero GPUs and needs no GPU compose file. Build and computation require no downloads. Fixed generators, single-thread numerical libraries and deterministic Torch operations support repeatability.
- task.toml allocates 4096 MB to the container. The stated 3 GiB workload ceiling is enforced separately by watch.py on summed worker-group RSS every 100 ms. Oracle peak was 867.59 MiB with no VRAM. Controls also ran with networking disabled and a 3 GiB container limit. The 565 s worker deadline inside 600 s is a resource guard. No speed comparison affects scoring.

## 4. Fairness and ground truth (20/20)

The public modules and contract specify direct bases, signatures, protected inputs, tensor order, physical units and scales, CPU float64, response tolerances, support, conservation, training sequence and both sets of inclusive limits. Three independent code checks follow.

1. In cohorts.py the signed squared dot product divided by candidate squared norm preserves cosine order because the target norm is common and signed squaring is increasing. Exact fractions avoid overflow and rounding ties. Stable iteration in ascending row order implements the index tie break.
2. In truth.measure the last forecast window takes ends 16–22 against bins 17–23. The mean uses seven transitions and six channels. Summing output derivatives gives the final bias gradient. Calibration instead uses all three eight-bin windows and negates the input gradient through both critic paths. The critic bias derivative keeps its positive sign.
3. audit.run requires the same positive support in all epochs, one death and three survivors per source, bounds with 1e-9 slack and outcome mass within 1e-8. truth.score applies priorities before sample variance, uses the finite-population correction, carries momentum 0.65 and accumulated error with squared weight 0.25, then averages over four epochs. watch.py separately checks each cohort and the 12-case RMS.

I recomputed RMS and maxima from the native oracle case rows. Reserve is 100 × (1 − observed / ceiling).

| Block | RMS | RMS limit | Maximum | Individual limit |
|---|---:|---:|---:|---:|
| Forecast | 0.078193 | 0.107 | 0.091779 | 0.128 |
| Mortality | 0.136839 | 0.18725 | 0.160615 | 0.224 |
| Calibration | 0.078194 | 0.107 | 0.091779 | 0.128 |
| Domain | 0.105558 | 0.14445 | 0.123904 | 0.1728 |

Minimum reserve exceeds 26.9% pooled and 28.2% individually, above the required 15%.

## 5. Native receipts and controls (20/20)

The Harbor executable used by B's launch script reports 0.28.0. Both job configs under synth/b-verify-jobs/<task-id>-{oracle,nop} select Docker. Trial result.json rewards match verifier/reward.txt and both exception_info fields are null. Both verifier/results.json files contain ordered IDs 0–11, no supervisor error and two cases each for shock, hypoxia, renal, fever, drift and gaps.

| Trial suffix | Reward | Passed | Worker seconds | Evidence |
|---|---:|---:|---:|---|
| Oracle JdiWtbZ | 1.0 | 12/12 | 24.128 | Four scores per case |
| Nop HmKesLF | 0.0 | 0/12 | 9.812 | Each case reached the unimplemented starter |

I checked B-REPORT.md against b-controls/blind4 scripts, logs and results. Standalone bypass earned 0.0 at the direct-base check before numerical scoring. Static, strong and archived round-zero winner each earned 0.0 with twelve scored failures spanning all six families. The strong control reconstructs the trajectory, uses eight starts and fourteen support sweeps with pairwise weight refinement. Its pooled errors were 0.256637, 0.410045, 0.162034 and 0.257676. The previous winner's were 0.788079, 1.014914, 1.311797 and 1.298579. Both failed on replay quality with valid interfaces. The bypass check establishes the required inheritance boundary, while substantive integration is independently visible in the reference computation.
