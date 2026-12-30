# Round 1 independent verification

## Decision

**needs_a_repair**. A standard bounded optimizer with the documented forward model passed all 408 checks twice. Both runs produced identical case records. The strong baseline failed zero axes and zero regimes. The oracle's closest limit still had 79.43% headroom. The public thresholds and this independently generated stress distribution do not discriminate the two implementations.

The archived Round 0 winner failed 114 checks, including all 42 numerical comparisons. Its pooled field error was 0.3955033878650982 against 0.0485. The standalone module failed the Backbone subclass check and the malformed control failed the float64 check. Worker failures are recorded as execution failures. See `b-controls/r1/check.log` for the worker diagnostics.

The counterexample is `b-controls/r1/strong/alignment.py` together with its telemetry adapter. On Combined, temporal RMS was 0.015425895009854517 for the oracle and 0.02154846547620094 for the strong control against 0.075. Margin RMS was 0.03106674208219122 and 0.0463252706521472 against 0.202. Even the strong control's closest score consumed only 28.73% of its limit.

For Role A, specify the intended severity ranges for sensor noise relative to field RMS, spatial conditioning, and contiguous blackout duration. The contract currently leaves these open. Recalibrate on independent subjects against the supplied strong control. For scale, limits of 0.0193 and 0.039 on the two Combined axes would leave approximately 20% oracle headroom on this sample and reject the baseline twice. These illustrative values need validation across seeds before adoption. No thresholds or fixtures were changed after inspecting results.


## Scope and independence

The public SHA-256 manifest matched all ten files. The only link was the generic license. I found no source attribution, paper identifiers, private paths, usernames, hostnames or mirrors in the public context. The neuro-signal ARM64 base inherits root. The starter retains the calibrated temporal and spatial encoders, attention pooling, fusion classifier and chronological covariance. No GPU is requested.

I archived the previous tests unopened. The new verifier was frozen in `b-controls/freeze.sha256` before solution inspection. Run `sha256sum -c` against that file from the task tests directory. The parent generates 72 windows with NumPy seeds [97021, regime index starting at 1, replicate starting at 0]. It sends one packet over a pipe and reads fixed-size numeric responses before advancing. Each subject starts a fresh isolated Python interpreter. Candidate files are imported from the workspace. No submitted prediction files are read.

## Coverage

Each of the six families has two subjects, six windows per subject and two electronics calibrations per subject. Bridge emphasizes dense high conductance. Blink adds large correlated eye pulses. Motion raises broadband witness energy. Burst increases unmarked contact transients. Blackout adds simultaneous three-sample losses. Combined stacks the disturbances and raises noise. All include endpoint conductances and delays, gain feedback across missing samples, saturation censoring, grouped loss, spikes and resets. The generator audit found 12.13–15.93% missing entries per window and 2–28 instants per window with every channel missing.

The full run has five source and AST checks, five checks per window, 42 quantitative comparisons and one memory check. The window checks cover field support, controller continuity, covariance and whitening, graph execution and telemetry, and decision preservation. There are 45 confident clean decisions. Hooks record inputs and outputs of all six required modules. The parent replays a separate frozen backbone on both submitted and clean aligned signals. It weights windows equally in pooled RMS and uses the worse subject RMS in each regime. Every check is mandatory. Integration failures short-circuit. Malformed submissions are tested privately since the contract only admits well-formed input packets.

The wrapper initializes a failing result before launching the 540-second timed process. It removes temporary files on exit. A monitor samples combined resident pages every 50 ms. The root container is shared under the contract's prohibition on process or grader interference.

## Results

| Run | Pass | Fail | Total evaluated | Reward | Peak sampled bytes |
|---|---:|---:|---:|---:|---:|
| Harbor oracle | 408 | 0 | 408 | 1.0 | 1228460032 |
| Harbor nop | 3 | 2 | 5 | 0.0 | 529666048 |
| nop | 3 | 2 | 5 | 0.0 | unsampled |
| standalone-bypass | 5 | 1 | 6 | 0.0 | 1093386240 |
| static | 366 | 42 | 408 | 0.0 | 1174839296 |
| strong | 408 | 0 | 408 | 1.0 | 1216221184 |
| round0 | 294 | 114 | 408 | 0.0 | 1207631872 |
| malformed | 5 | 1 | 6 | 0.0 | 1096658944 |

Native Harbor 0.28.0 had zero exceptions. Oracle verification took 32.322753 s and nop took 1.487542 s. The 600 s budget is 18.56 times oracle verification time. Trial logs are in `synth/b-verify-jobs/bme-115-ieeejbhi-dbconformer-dual-branch-c-{oracle,nop}`.

The bypass uses a standalone tensor module. Static regresses witnesses, projects onto the supplied subspace and band, and assumes unit gain. The malformed control returns float32 fields. Round 0 uses the archived winning source files unchanged. The independent strong solver jointly fits band-limited coefficients, pickup, conductances, delays and base gain with bounded L-BFGS-B and a three-stage Cauchy loss. It propagates the exact buffered gain recursion and its reverse derivative, caches calibration and carries chronological alignment. The private audit checked 27 directional derivatives on reset and continuation windows with maximum scaled discrepancy 2.77e-8.

## Numerical comparisons

Headroom is 100 × (1 − oracle / ceiling). Scores below use round-trip decimal representations. All comparisons use full precision.

| Scope | Axis | Oracle | Strong | Ceiling | Oracle headroom | Strong verdict |
|---|---|---:|---:|---:|---:|---|
| Pooled | Field | 0.007215438457294103 | 0.007521489532742704 | 0.0485 | 85.123% | pass |
| Pooled | Erased | 0.009986694366876188 | 0.010301516707720561 | 0.063 | 84.148% | pass |
| Pooled | Gain | 0.0013320870831717293 | 0.0013730742459699126 | 0.0104 | 87.191% | pass |
| Pooled | Temporal | 0.006917903113604891 | 0.00799545914934152 | 0.051 | 86.435% | pass |
| Pooled | Weights | 2.842342061556653e-06 | 2.948231807368667e-06 | 2e-05 | 85.788% | pass |
| Pooled | Margin | 0.01424283891417326 | 0.01662185547242114 | 0.117 | 87.827% | pass |
| Bridge | Field | 0.007506445585549936 | 0.007852755071805063 | 0.048 | 84.362% | pass |
| Bridge | Erased | 0.009989742754849523 | 0.010367130039400478 | 0.06 | 83.350% | pass |
| Bridge | Gain | 0.001677687853162128 | 0.001583742036038577 | 0.011 | 84.748% | pass |
| Bridge | Temporal | 0.00802326857087145 | 0.0071491279624817826 | 0.063 | 87.265% | pass |
| Bridge | Weights | 3.1755985812965322e-06 | 3.191105374355178e-06 | 2.25e-05 | 85.886% | pass |
| Bridge | Margin | 0.014935331843984375 | 0.01314943875000451 | 0.155 | 90.364% | pass |
| Blink | Field | 0.006353096734830395 | 0.006598968554388288 | 0.047 | 86.483% | pass |
| Blink | Erased | 0.009028516275836852 | 0.009128050756621072 | 0.058 | 84.434% | pass |
| Blink | Gain | 0.0012012061634963486 | 0.0013795274987336516 | 0.0125 | 90.390% | pass |
| Blink | Temporal | 0.005441355769504464 | 0.005378332842448208 | 0.045 | 87.908% | pass |
| Blink | Weights | 2.645715817734986e-06 | 2.8665392746071837e-06 | 2.4e-05 | 88.976% | pass |
| Blink | Margin | 0.011538670982325605 | 0.010764690829496944 | 0.094 | 87.725% | pass |
| Motion | Field | 0.007101171906236365 | 0.007433026361735178 | 0.053 | 86.602% | pass |
| Motion | Erased | 0.009354290181080758 | 0.009815589951356713 | 0.071 | 86.825% | pass |
| Motion | Gain | 0.0015710370124354864 | 0.001703139326369687 | 0.0113 | 86.097% | pass |
| Motion | Temporal | 0.007887317523059025 | 0.007150409022675114 | 0.068 | 88.401% | pass |
| Motion | Weights | 3.0309268034075834e-06 | 3.3187271910416356e-06 | 2.2e-05 | 86.223% | pass |
| Motion | Margin | 0.020692771653995422 | 0.016335196898514176 | 0.174 | 88.108% | pass |
| Burst | Field | 0.006542164256310571 | 0.006743801608889563 | 0.046 | 85.778% | pass |
| Burst | Erased | 0.010432471754393836 | 0.010185655108307243 | 0.058 | 82.013% | pass |
| Burst | Gain | 0.0011903693242125719 | 0.0012967147686423085 | 0.0112 | 89.372% | pass |
| Burst | Temporal | 0.004776912510095585 | 0.00403871697368873 | 0.047 | 89.836% | pass |
| Burst | Weights | 2.8048445784962486e-06 | 3.0217672412093176e-06 | 1.85e-05 | 84.839% | pass |
| Burst | Margin | 0.009216999306615013 | 0.0072005990908909955 | 0.088 | 89.526% | pass |
| Blackout | Field | 0.007211576478327902 | 0.007561584537853523 | 0.0465 | 84.491% | pass |
| Blackout | Erased | 0.010673957173467795 | 0.011019393531185494 | 0.06 | 82.210% | pass |
| Blackout | Gain | 0.0013698831885857246 | 0.0013610597742286018 | 0.0082 | 83.294% | pass |
| Blackout | Temporal | 0.006919160558638739 | 0.005153131342746053 | 0.05 | 86.162% | pass |
| Blackout | Weights | 2.6757080720618378e-06 | 2.8372977243461037e-06 | 1.95e-05 | 86.278% | pass |
| Blackout | Margin | 0.012116559037391282 | 0.00872374959814965 | 0.098 | 87.636% | pass |
| Combined | Field | 0.009146863367145952 | 0.00949962087953051 | 0.064 | 85.708% | pass |
| Combined | Erased | 0.013253421192206967 | 0.013596749139971866 | 0.085 | 84.408% | pass |
| Combined | Gain | 0.0014263196541786428 | 0.0016972942589480158 | 0.013 | 89.028% | pass |
| Combined | Temporal | 0.015425895009854517 | 0.02154846547620094 | 0.075 | 79.432% | pass |
| Combined | Weights | 3.474584671888361e-06 | 3.3668019110513196e-06 | 2.2e-05 | 84.206% | pass |
| Combined | Margin | 0.03106674208219122 | 0.0463252706521472 | 0.202 | 84.620% | pass |

## Reproduction

From the repository root on the ARM64 host, with the local base image installed, run

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
docker build --network none -t bmebench-b-$id:verify tasks/$id/environment
authoring/$id/b-controls/r1/check.sh strong static standalone-bypass nop round0 malformed
docker rmi -f bmebench-b-$id:verify
```

Each private control directory retains its own `logs/verifier/results.json`. The native jobs use the same frozen tests. The manual replay uses a fresh container for each control.
