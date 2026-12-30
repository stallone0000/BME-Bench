# Role A · Round 1 · motor-strip EEG monitor

**Ready for independent verification.** The archived winner earned 1.0 on the archived task and 0.0 on Round 1. It completed all 72 windows, missed every fidelity limit and reversed two confident decisions. The stronger calibration-aware control passed every hard check and missed at least two numerical limits in each of the six regimes. The oracle passed 480 of 480 checks in each of three runs.

## System and upstream grounding

The task keeps the original single streaming path. The paper's OpenBMI preprocessing section lists the exact 20 electrodes, 256 Hz, 4–40 Hz and on-arrival alignment. The fixed graph derives from the active temporal and spatial embedding, encoder, attention and classifier paths in `models/DBConformer.py`. The covariance update comes from `utils/alg_utils.py`. The private pin, adaptations, training and license are in `PROVENANCE.md`. The graph, calibration, starter covariance routine and starter decoder have the same digests as Round 0. The private eight-epoch rebuild reproduced the checkpoint byte for byte (see `results/r1/checkpoint.log`). The checkout is clean at 02cf63206087045c5cd0e8fa882831102e6fd01b.

The acquisition system is a bench extension with simulated voltages. The grid has 29 undirected conductive links around an empty FCz site. Shunt currents redistribute the field while preserving its column sums. Fractional delay mixes consecutive samples. Eye and motion pickup then enter a block-buffered gain controller. Its detector sees all voltages, even when telemetry is censored. Each half-second of detector energy affects the next target, gain interpolation and all subsequent targets through the decaying state.

Each session includes two electronics configurations with one to three unexcited windows following each reset. Only two half-second intervals per reset carry common and contact-specific tones. The last raw sample and terminal gain cross packet boundaries. On a cap reset both are reinitialized and the bridge, delay and base gains change. The online subject covariance persists. Every returned gain must honor the terminal knot previously committed. Every returned field affects all later alignment. The phantom has independent colored sources, changing motor rhythms and rebound, correlated witnesses, heteroscedastic noise, clustered missing banks, clipping, isolated outliers and contiguous pops. Each stress has two independent subjects.

The parent generates a packet and reads a complete fixed-size reply before producing the next packet. A fresh worker handles each session. It traces the exact x, prior reference and counter supplied to EA, the updated covariance, the six model calls and the loaded state. The parent computes the independent normalization and replays both clean and submitted signals. This is zero future-window access through the API. The current four-second buffer is available in full. The shared container assumes compliance with the prohibition on accessing tests or manipulating processes. It does not isolate a malicious root user.

## Why the earlier strategy fails

`a-controls/r0_winner/reconstruct.py` extracts the 13 editing commands from the winning Harbor trajectory, including its intermediate rollbacks. `replay.sh` applies those edits to the archived starter. The final pair of Python files is preserved and copied verbatim by `solve.sh`. The trial did not export a workspace snapshot. Reproduction is established by replaying the edits and matching all 444 original case records exactly, including floating-point values. The original and replayed resident memory samples can differ.

The winner fits independent contact gain and pickup curves around a common pilot, with adaptive spectral covariance, burst rejection and a joint source inversion. Its graph and EA integration still pass. Conductance and delay now change the spatial and phase response before pickup. During silent windows a fresh gain fit loses the calibration scale. The winner misses 72 boundary checks, two decision checks and 42 numerical limits. Its pooled field error alone is 0.344617 against 0.0485. The quantitative rejection stands even without the added boundary invariant.

The oracle estimates the shared conductive network jointly with the contact delays, base gains, witness curves and band-limited modes during excitation. The derivative includes the detector's effect on later blocks. Local nuisance elimination and a second elimination for the linked conductances condition the projected source solve. Residual weighting accounts for clustered faults. The stored calibration is used in silent periods with fresh sources and pickup. Only the packet stream and published specifications enter this solution.

The strong control uses robust second-difference sinusoidal regression with both quadratures, witness regressors and complete stencils. It estimates fractional delay from the phase of the conserved common carrier and fits a bounded symmetric shunt network to the complex tag responses. It retains this carrier estimate of the bridge and jointly refines delays, base gains, witness curves, detector dynamics and colored sources. It uses 17 outer iterations, burst weights, online alignment and the full calibrated graph. In a development experiment with continuous excitation, this approach missed only two regimes. The final drive uses a quarter duty cycle during reset and a smaller common amplitude. Both implementations use the identical published drive timing and amplitudes. The final control still passes both field metrics everywhere. Calibration errors propagate into electrode pooling in every regime and into the temporal state and margin in three regimes. The continuous-drive runs are retained under `development/continuous/`.

The static control uses the same carrier calibration, a fixed contact gain and delay per configuration, masked robust witness fitting and iterative projected reconstruction through the inferred bridge. The standalone control runs a separate least-squares correction, interpolation, spectral projection and lateral power decision without installing the required integration. The untouched starter runs its smoke check. Both are rejected by the two changed-file checks before scoring, as expected.

## Frozen results

All direct runs used fresh Linux ARM64 Docker containers on DGX Spark, two CPUs, 3 GiB with swap disabled, no network and no GPU. Times below measure the verifier script. The two native Harbor trials also used Docker. All case records agree exactly across the three oracle runs, including all 53 confident decisions, and neither native trial reported an exception. Peak sampled parent plus worker RSS was 1,223,401,472 bytes across oracle runs. Sampling can double-count shared pages and miss brief peaks. The slowest verifier took 56.704307 s, giving 9.52× headroom to the internal 540 s guard and 10.58× to the 600 s budget.

| Run | Reward | Pass / attempted | Pooled misses | Regime misses out of 36 | Seconds |
|---|---:|---:|---:|---:|---:|
| Archived winner | 0.0 | 364 / 480 | 6 | 36 | 117.684 |
| Strong calibration | 0.0 | 458 / 480 | 4 | 18 | 52.917 |
| Static | 0.0 | 438 / 480 | 6 | 36 | 39.984 |
| Standalone | 0.0 | 3 / 5 | — | — | 1.271 |
| Starter | 0.0 | 3 / 5 | — | — | 1.612 |
| Oracle 1 | 1.0 | 480 / 480 | 0 | 0 | 49.172 |
| Oracle 2 | 1.0 | 480 / 480 | 0 | 0 | 49.410 |
| Harbor oracle | 1.0 | 480 / 480 | 0 | 0 | 56.704 |
| Harbor starter | 0.0 | 3 / 5 | — | — | 2.050 |

The independent frame audit in `physics_audit.py` checks nodal balance, injection, delay carry, pickup span, detector recursion, gain continuity and clean support across 72 windows. Clean replay produced 35 negative and 37 positive margins. Removing the temporal or spatial representation moved margins by 4.362 or 0.286 RMS respectively. Uniform pooling moved them by only 1.13e-5 RMS, supporting the separate electrode-weight constraint. The observations concern synthetic monitor fidelity only.

## Six axes and two scopes

Each regime limit applies to the worse of two session RMS scores separately for each axis. Pooled RMS uses equal window weight. A solution may preserve overall amplitude yet miss censored intervals, track the field yet distort attention, or preserve a decision while changing temporal states. Headroom is 100 × (limit − oracle) / limit. It ranges from 16.51% to 18.26% over all 42 binding ceilings. Using the oracle as denominator gives 19.77% to 22.34%. Numerical limits were calibrated on this fixed suite and are specific to it. The hard checks are binary. Values below are rounded only for presentation. Bold strong-control values exceed the limit.

| Scope | Axis | Oracle | Limit | Headroom | Strong | Winner |
|---|---|---:|---:|---:|---:|---:|
| Bridge | field | 0.0398399 | 0.048 | 17.00% | 0.04498371 | 0.4108109 |
| Bridge | erased | 0.04921534 | 0.06 | 17.97% | 0.05372943 | 0.4259037 |
| Bridge | gain | 0.009041933 | 0.011 | 17.80% | **0.02318089** | 0.2352128 |
| Bridge | temporal | 0.05161371 | 0.063 | 18.07% | **0.2331317** | 0.5713015 |
| Bridge | weights | 1.874694e-05 | 2.25e-05 | 16.68% | **3.67285e-05** | 0.0003323689 |
| Bridge | margin | 0.1277724 | 0.155 | 17.57% | **0.6371356** | 1.464353 |
| Blink | field | 0.03883521 | 0.047 | 17.37% | 0.04303183 | 0.340504 |
| Blink | erased | 0.04788563 | 0.058 | 17.44% | 0.05636784 | 0.3546239 |
| Blink | gain | 0.01025163 | 0.0125 | 17.99% | **0.02543887** | 0.242352 |
| Blink | temporal | 0.03741471 | 0.045 | 16.86% | **0.1424136** | 1.523134 |
| Blink | weights | 2.003851e-05 | 2.4e-05 | 16.51% | **3.991528e-05** | 0.0003814671 |
| Blink | margin | 0.07725365 | 0.094 | 17.82% | **0.3166838** | 3.538094 |
| Motion | field | 0.04373378 | 0.053 | 17.48% | 0.0460999 | 0.328143 |
| Motion | erased | 0.05881437 | 0.071 | 17.16% | 0.06134117 | 0.3490883 |
| Motion | gain | 0.009365594 | 0.0113 | 17.12% | **0.01634908** | 0.2081914 |
| Motion | temporal | 0.05590593 | 0.068 | 17.79% | 0.05194864 | 1.360108 |
| Motion | weights | 1.818058e-05 | 2.2e-05 | 17.36% | **2.785025e-05** | 0.0003403981 |
| Motion | margin | 0.14402 | 0.174 | 17.23% | 0.1163367 | 2.938417 |
| Burst | field | 0.03764538 | 0.046 | 18.16% | 0.04075017 | 0.2957804 |
| Burst | erased | 0.04779926 | 0.058 | 17.59% | 0.05134718 | 0.3092563 |
| Burst | gain | 0.009267276 | 0.0112 | 17.26% | **0.0173803** | 0.2051633 |
| Burst | temporal | 0.03898898 | 0.047 | 17.04% | 0.04393851 | 0.4772121 |
| Burst | weights | 1.512131e-05 | 1.85e-05 | 18.26% | **2.678057e-05** | 0.0002486927 |
| Burst | margin | 0.07236783 | 0.088 | 17.76% | 0.08089715 | 0.8082942 |
| Blackout | field | 0.03837359 | 0.0465 | 17.48% | 0.04204362 | 0.3243216 |
| Blackout | erased | 0.04987953 | 0.06 | 16.87% | 0.05382193 | 0.3396379 |
| Blackout | gain | 0.006738537 | 0.0082 | 17.82% | **0.018191** | 0.2127281 |
| Blackout | temporal | 0.04131879 | 0.05 | 17.36% | 0.03674073 | 0.705384 |
| Blackout | weights | 1.600433e-05 | 1.95e-05 | 17.93% | **2.585087e-05** | 0.0002861734 |
| Blackout | margin | 0.08132809 | 0.098 | 17.01% | 0.07128228 | 1.904777 |
| Combined | field | 0.05294325 | 0.064 | 17.28% | 0.05718353 | 0.415515 |
| Combined | erased | 0.07002217 | 0.085 | 17.62% | 0.07409689 | 0.4342898 |
| Combined | gain | 0.01075865 | 0.013 | 17.24% | **0.0307028** | 0.2273346 |
| Combined | temporal | 0.06190325 | 0.075 | 17.46% | **0.1792523** | 1.140462 |
| Combined | weights | 1.823355e-05 | 2.2e-05 | 17.12% | **5.930382e-05** | 0.0002961162 |
| Combined | margin | 0.1669679 | 0.202 | 17.34% | **0.3813411** | 2.707752 |
| Pooled | field | 0.04003518 | 0.0485 | 17.45% | 0.04472808 | 0.3446172 |
| Pooled | erased | 0.05180357 | 0.063 | 17.77% | 0.05679794 | 0.3623515 |
| Pooled | gain | 0.008558942 | 0.0104 | 17.70% | **0.02009499** | 0.2141015 |
| Pooled | temporal | 0.04213066 | 0.051 | 17.39% | **0.1028833** | 0.7948255 |
| Pooled | weights | 1.658508e-05 | 2e-05 | 17.07% | **3.272718e-05** | 0.0002690911 |
| Pooled | margin | 0.09678246 | 0.117 | 17.28% | **0.2498796** | 1.790637 |

## Reproduction and handoff

Run the following in this authoring directory. The first command checks the preserved replay against the archived starter and tests. The direct benchmark writes each control's log, case records and reward to `results/r1/<run>/`. The final command also checks the original trajectory's verifier records, the published limits, all task hashes, both native results and exact case equality.

```bash
bash a-controls/r0_winner/check.sh
bash benchmark.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop oracle1 oracle2
sha256sum -c results/r1/controls.sha256
python3 verify_r1.py
```

`results/r1/evidence.json` summarizes the frozen runs. The native jobs are under `harbor/r1-final-oracle` and `harbor/r1-final-nop`. Use `harbor run -a oracle -p <task-path>` or the same invocation with `-a nop` for new trials. `PUBLIC-HANDOFF.md` covers only the public surface. `results/r1/task.sha256` additionally covers the verifier and oracle. Older Role B and C reports refer to Round 0. A new solver attempt and independent Role B review remain outside this authoring pass.
