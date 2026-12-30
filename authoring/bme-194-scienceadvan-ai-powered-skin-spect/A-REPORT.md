# Role A engineering report, Round 2

## Scope and provenance

This is one offline inverse problem on the two-CPU physics-robotics stack, in T10_TDST. I read B-REPORT.md before editing. That report and the B and C status files describe the prior round. The earlier A handoff, status, report and controls are in round1/. The previous task under easy-pool is unchanged.

I checked the upstream revision eb1498abd13aa8ec31cc4bff036e99273739b4a1 and the frozen payload against PROVENANCE.md. The .dat and .dpic readers, white and dark calibration, column/row conventions, parameter images, masked L1-normalized crop, bilinear resampling, 100-band ResNeSt-14d feature tensors and two logits remain in the execution path. All paired acquisitions are synthetic. The added filter, optical registration, physiology and detector dynamics are instrument and phantom assumptions. No patient records, clinical endpoints or claims of vendor equivalence are involved.

## Physical changes

Both acquired planes now depend on cumulative dose with a pixel-specific exponential oxygen loss. The same transfer must appear as a gain in deoxygenated load at every native pixel. Stationarity and closed haemoglobin balance are checked over the full field, even outside the scoring mask.

Two spectral arms sample different rows before line mixing. Stretch acts on the displaced arm as well as the reference arm. Stretched geometry and filter transmission are uncertain on return. The filter mode overlaps the haemoglobin contrast. Detector history includes both per-band persistence and a saturable reservoir driven by short-wave light. These states decay differently over turnaround. A clipped observation leaves both histories intact.

The public driver still accepts the same two method implementations and writes the same arrays. The smoke contains a single small, noiseless, stationary interface fixture. The hidden verifier extends the previous verifier to four groups of 24 independent pairs. The groups emphasize turnaround, tracker bias and slips, strongly dispersive mixing over dense vessels, and monitor blocks with readout defects. Each group has its own six ceilings. The six pooled limits are stricter than the mean local ceilings. Every limit is public. Renamed reversed execution, immutable inputs, pre/post AST and file checks, hard feasibility, peak RSS and time limits are independent gates.

## Reference and challengers

The reference estimates the joint illumination, filter, displacement, stretch, half-dose tissue and local loss rate. Its robust count objective includes two spatial derivative orders with cross-channel regularization. A compiled adjoint follows both detector histories backwards and accumulates lamp, tissue and motion derivatives. The final conversion enforces physically feasible endpoints. The private probe compares the C loss with the verifier's separate NumPy simulator and checks the image, motion, illumination and entire objective gradients by finite differences in every regime. Both public smoke modes also run there.

The exact Round 1 winner is in a-controls/r1_winner. replay_r1.py restores the starter from the archive and replays the recorded six workspace-writing commands, including template string escaping. Only the resulting two hook modules and reconstruction.py are installed. It fits the original two sweeps, models column persistence across the pause, and uses a coupled illumination preconditioner. The original replay matched all full-precision scores in the archived Harbor trial. The numerical failure on the upgraded task occurs after the same solver passes the driver and conservation checks.

The strong baseline estimates translation and stretch by robust two-scale registration on apparent total haemoglobin with both sensor priors. It also fits the return filter separately, projecting the paired log contrast off the two arm-specific tissue subspaces with robust weights, combining across rows and fusing with the pilot under a curvature penalty. It freezes those calibration and registration estimates in the full nonlinear count fit of tissue kinetics, lamp corrections and both detector states. The static control uses the moving dual-arm count model with time-invariant tissue. The independent executable reads the binary measurements, estimates illumination, fits tissue and projects the endpoints. A direct run checks that its outputs are valid. It supplies no implementations of the two required methods. The no-op leaves the workspace intact.

## Validation protocol

The build used linux/arm64 and tag bmebench-a-bme-194-scienceadvan-ai-powered-skin-spect:r2. run_r2.sh starts disposable offline containers with two CPUs, four thread environment limits of 2, 4 GiB memory and read-only mounts for the implementation and tests. The reference also limits its small BLAS operations to one worker. The verifier uses a separate 3 GiB peak RSS gate on the driver. The driver and two-sample repeat run have 960 s and 90 s. The verifier has 1440 s. These budgets account for 96 larger coupled fits and 192 truth/estimate encoder batches per suite.

All paths below are relative to this authoring folder. logs/r2/ holds raw JSON, reward files and timing records. replay-original/ passed 60/60 and reproduced 42/42 unrounded Harbor metrics exactly. The recovered reconstruction.py has SHA-256 `32b1b2af9ab0d08e57a3e4c67cb1f010f9228b42f596a118e802e3ab3230de94`. final-probe/output gives maximum relative loss error 2.1e-15 and maximum directional derivative error 1.96e-07. final-bypass_check/output records the four valid direct runs.

pilot-dev and pilot-cal used master seeds 28017071 and 31507371, with provisional thresholds. calibrate_r2.py used their means for the first pass. The first holdout (487364759) passed, but its local exchange headroom ranged from 9.91% to 24.78%. That holdout became a third calibration set. One early two-stage variant that froze only registration failed just the motion regime on the pilot. It is preserved in prebalance/strong_competent_baseline. The final staged baseline has independent estimators for both the geometry and the return filter.

The first frozen version and its runs are recorded under prebalance/ and logs/r2/prebalance/. I stopped two superseded repetitions and a superseded winner run. Their partial logs do not count as verification. The final design controls sampling variability by drawing one independent pair in each cell of a 4 by 6 grid of dose exponent and filter phase in every regime. The same ranges are retained with independent variation inside each cell. balance_r2.py sets limits from all three pilot means, targeting 18.7% pooled and 19.8% local. The verifier and driver budgets include allowance for shared-host load, which approached the original fourfold margin. The repeat probe duration, number of CPUs and memory budgets were held fixed.

freeze_r2.py fixed all task bytes in frozen-r2.sha256 before drawing fresh master 710415658. In the validation copy only BASE_SEED changed. Every individual pair uses master + 1000 × zero-based regime + pair index. Acquisition, anatomy, calibration and noise are regenerated. No limits depend on the running solver. Role B still needs to independently verify the upgraded task.

## Results

Every oracle run passed 50/50. Each repeat ran in a new container. Complete output digests and all full-precision metrics matched exactly. Reversed and renamed output discrepancies were zero. The wall column includes container startup, installation, generation, driver, reversed probe, scoring and teardown. The runtime factor takes the smallest budget ratio across the two driver runs and total wall time, adding one second to the latter for timestamp rounding.

| Run | Reward | Wall s | Driver s | Reverse s | Scoring s | Max driver MiB | Min factor |
|---|---:|---:|---:|---:|---:|---:|---:|
| final-dev | 1.0 | 261 | 137.274 | 6.466 | 111.758 | 323.14 | 5.496× |
| final-fresh | 1.0 | 294 | 183.435 | 2.535 | 102.241 | 325.91 | 4.881× |
| repeat-dev | 1.0 | 216 | 133.887 | 4.151 | 72.027 | 323.6 | 6.636× |
| repeat-fresh | 1.0 | 205 | 127.697 | 2.231 | 69.645 | 325.12 | 6.990× |

The margin is 100 × (1 − error / ceiling), computed on unrounded values. Every row is mandatory.

| Group | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Gain | 0.000977 | 0.00079689 | 18.43% | 0.00080275 | 17.84% |
| Pooled | Spectrum | 0.003500 | 0.00284243 | 18.79% | 0.00287835 | 17.76% |
| Pooled | Oxygen | 0.014909 | 0.01207844 | 18.99% | 0.01232090 | 17.36% |
| Pooled | Exchange | 0.020035 | 0.01616168 | 19.33% | 0.01681136 | 16.09% |
| Pooled | Detail | 0.011737 | 0.00954181 | 18.70% | 0.00953409 | 18.77% |
| Pooled | Response | 0.011738 | 0.00952361 | 18.87% | 0.00964957 | 17.79% |
| Turnaround | Gain | 0.001040 | 0.00083243 | 19.96% | 0.00085247 | 18.03% |
| Turnaround | Spectrum | 0.003795 | 0.00302813 | 20.21% | 0.00312675 | 17.61% |
| Turnaround | Oxygen | 0.016396 | 0.01298969 | 20.78% | 0.01353661 | 17.44% |
| Turnaround | Exchange | 0.021602 | 0.01694283 | 21.57% | 0.01827598 | 15.40% |
| Turnaround | Detail | 0.012637 | 0.01007725 | 20.26% | 0.01017549 | 19.48% |
| Turnaround | Response | 0.012732 | 0.01017920 | 20.05% | 0.01044580 | 17.96% |
| Motion | Gain | 0.000974 | 0.00077980 | 19.94% | 0.00078518 | 19.39% |
| Motion | Spectrum | 0.003143 | 0.00253007 | 19.50% | 0.00253104 | 19.47% |
| Motion | Oxygen | 0.013611 | 0.01104071 | 18.88% | 0.01104288 | 18.87% |
| Motion | Exchange | 0.017665 | 0.01451343 | 17.84% | 0.01452747 | 17.76% |
| Motion | Detail | 0.010996 | 0.00878127 | 20.14% | 0.00879307 | 20.03% |
| Motion | Response | 0.010513 | 0.00842048 | 19.90% | 0.00834886 | 20.59% |
| Chromatic | Gain | 0.000908 | 0.00074525 | 17.92% | 0.00074491 | 17.96% |
| Chromatic | Spectrum | 0.003551 | 0.00287261 | 19.10% | 0.00285783 | 19.52% |
| Chromatic | Oxygen | 0.014316 | 0.01167803 | 18.43% | 0.01159700 | 18.99% |
| Chromatic | Exchange | 0.019474 | 0.01580694 | 18.83% | 0.01607459 | 17.46% |
| Chromatic | Detail | 0.011901 | 0.00970806 | 18.43% | 0.00948606 | 20.29% |
| Chromatic | Response | 0.011900 | 0.00954135 | 19.82% | 0.00969528 | 18.53% |
| Monitor/readout | Gain | 0.001039 | 0.00083009 | 20.11% | 0.00082842 | 20.27% |
| Monitor/readout | Spectrum | 0.003704 | 0.00293892 | 20.66% | 0.00299778 | 19.07% |
| Monitor/readout | Oxygen | 0.016132 | 0.01260531 | 21.86% | 0.01310711 | 18.75% |
| Monitor/readout | Exchange | 0.022500 | 0.01738355 | 22.74% | 0.01836741 | 18.37% |
| Monitor/readout | Detail | 0.012060 | 0.00960064 | 20.39% | 0.00968173 | 19.72% |
| Monitor/readout | Response | 0.012453 | 0.00995342 | 20.07% | 0.01010833 | 18.83% |

## Control discrimination

The four counts give failed local metrics out of six in contract order. The first three controls passed every non-accuracy check. The last two were rejected by both AST checks before driver execution.

| Control | Reward | Passed | Local misses | Gain | Spectrum | Oxygen | Exchange | Detail | Response |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 20/50 | 6 / 6 / 6 / 6 | 0.0663078 | 0.0319969 | 0.0863993 | 0.1272221 | 0.0217126 | 0.1904929 |
| strong_competent_baseline | 0.0 | 34/50 | 2 / 4 / 4 / 3 | 0.0009366 | 0.0034638 | 0.0159239 | 0.0230401 | 0.0105180 | 0.0123525 |
| decoupled_or_static | 0.0 | 23/50 | 5 / 5 / 6 / 6 | 0.0022404 | 0.0170052 | 0.1155390 | 0.2134634 | 0.0116419 | 0.0781874 |
| standalone_bypass | 0.0 | 4/7 | N/A | — | — | — | — | — | — |
| nop | 0.0 | 4/7 | N/A | — | — | — | — | — | — |

## Reproduction

From the benchmark root, set `a=authoring/bme-194-scienceadvan-ai-powered-skin-spect` and `t=tasks/bme-194-scienceadvan-ai-powered-skin-spect`. Build with `docker build -t bmebench-a-bme-194-scienceadvan-ai-powered-skin-spect:r2 "$t/environment"`. Use a unique log directory name for each run. The commands below use the same read-only solution and test mounts as the recorded runs.

```bash
bash "$a/run_r2.sh" oracle check-dev
bash "$a/run_r2.sh" oracle check-fresh 710415658
bash "$a/run_r2.sh" r1_winner check-original original
for method in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    bash "$a/run_r2.sh" "$method" "check-$method"
done
docker rmi -f bmebench-a-bme-194-scienceadvan-ai-powered-skin-spect:r2 || true
```

The expected complete output digests for the two oracle suites are `818d9a5fdc20c72a26f91cd34a26bd224f0497d92658143fcdb02a80f3090a4e` and `fe966ac5fa87ddb5a6a778fc2bdae5d628fe9dcd5c703a8055e192c616954698` in that order. Results are in each run's results.json. The original comparison uses the archived tests. The frozen public source differs only inside the editable method body and in the smoke and contract relative to the original replay image.

## Handoff

The 30 ceilings had 15.40% to 22.74% headroom across both suites. The minimum observed runtime factor was 4.881×. These are measured results on this host and the stated seeds. audit_r2.py checked the full task including raw model bytes and wrote PUBLIC-HANDOFF.md with the 12 public hashes. certify_r2.py checks these hashes, public/verifier threshold agreement, replay equality, probe results, control failures and repeatability before writing the status.
