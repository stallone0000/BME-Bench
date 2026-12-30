# Independent verification of two-camera pulse recovery

**Disposition — needs_a_repair.** A classical multiscale estimator passes the frozen benchmark. The single-scale estimator misses only one of 142 checks. The requested discrimination gate fails even though the native oracle and nop rewards are correct.

## Scope and independence

I checked the handoff digests, public source, binary strings and Dockerfile. No provenance or machine identifiers surfaced. The authorized imaging base inherits root. The task explicitly uses CPU and zero GPUs. The upstream dataset and dual-encoder network with channel excitation, attention and skip connections are present. No generic training or prediction file can substitute for the two methods and frozen decoding path.

The prior verifier, controls and reports were moved aside unread before design. I calibrated the pulse model using the public decoder on clean inputs. The initial hashes in b-controls/freeze.sha256 precede solution inspection. An initial transport stall required switching the parent from a timed pipe write to a private sensor file descriptor. Only judge.py changed. The final hashes in b-controls/final.sha256 cover both completed Harbor runs and controls. No acquisition, score or threshold changed after the initial freeze.

## Hidden workload

The independent generator uses seed components 702519, regime and replicate. Five records per regime vary beat spacing, pulse asymmetry, rebound, delay, heteroscedastic noise and signed calibration. The clean pulse distribution is narrow at 63–65 samples per nominal beat. This limits evidence about difficulty at other heart rates. The 12 regimes test high nuisance motion, elevated wrist noise, elevated facial noise, reversing delay reaching ±5, regional dropout, wrist outage, facial outage, shared upstroke gaps, shared rebound gaps, wrist pulse-like artifacts, facial pulse-like artifacts and combined disturbances.

Each regime carries equal weight. Each has five record integrity checks and six mean error checks. Six pooled checks and four execution checks bring the total to 142. All are mandatory. Invalid output, wrong length, nonfinite values, offset violations, crashes and timeouts fail closed. The public contract specifies valid sensor records only. No invented malformed sensor inputs are scored.

The unprivileged worker runs both methods in shuffled order with an interleaved exact replay. Only sensor data enters the worker. The parent verifies frozen hashes and method definitions, then decodes fresh bounded binary responses with the independent network. The tests directory is restricted during execution. The resource check monitors peak worker RSS, not aggregate simultaneous child memory. The worker shares the Harbor container and is not a complete hostile-code sandbox.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verify seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 142 | 0 | 6.569998 | 0 |
| nop | 0.0 | 3 | 1 | 2.833793 | 0 |

The 600 s timeout is 91.32 times the oracle verification duration. Timings use Harbor trial verifier timestamps. Both final jobs reported zero errors. Run b-controls/harbor.sh from the repository root to reproduce.

## Control matrix

| Control | Pass | Fail | Total executed | Reward |
|---|---:|---:|---:|---:|
| nop | 3 | 1 | 4 | 0.0 |
| standalone-bypass | 3 | 1 | 4 | 0.0 |
| static | 92 | 50 | 142 | 0.0 |
| strong | 141 | 1 | 142 | 0.0 |
| multiscale | 142 | 0 | 142 | 1.0 |

The starter and standalone predictor stop at the missing pipeline. Static uses weighted demixing with zero delay. Strong uses robust spatial regression, delay fitting on short integrated differences and a robust sparse reconstruction with a third-difference penalty. Multiscale uses five difference spans and Cauchy refinement. It uses no contact labels, generator constants or learned weights. Run b-controls/run.sh from the repository root. Per-case JSON is retained under each control. No previous-round strategy was identified.

## Continuous errors

Headroom equals 100 × (limit − oracle) / limit. Worst rows take the maximum of each method across the twelve group means independently. Values are rounded for display only.

| Scope | Error | Limit | Oracle | Headroom | Strong | Multiscale |
|---|---|---:|---:|---:|---:|---:|
| pooled | wave | 0.091 | 0.0690163743 | 24.16% | 0.0698956692 | 0.0698209386 |
| pooled | slope | 0.0265 | 0.0206355324 | 22.13% | 0.0206906774 | 0.0206842182 |
| pooled | spectrum | 0.0455 | 0.0346453018 | 23.86% | 0.0353615182 | 0.0353440439 |
| pooled | timing | 2.38 | 0.496031746 | 79.16% | 0.534391534 | 0.740740741 |
| pooled | registration | 1.68 | 0.418486412 | 75.09% | 0.7472899 | 0.591916463 |
| pooled | rebound | 0.0365 | 0.0175444989 | 51.93% | 0.0176210325 | 0.0176797769 |
| worst regime | wave | 0.1 | 0.077066991 | 22.93% | 0.083416813 | 0.0828853289 |
| worst regime | slope | 0.0295 | 0.0218203743 | 26.03% | 0.0221874849 | 0.0221093149 |
| worst regime | spectrum | 0.057 | 0.0392089048 | 31.21% | 0.0437342186 | 0.043562217 |
| worst regime | timing | 3.5 | 1.34920635 | 61.45% | 1.34920635 | 2.68253968 |
| worst regime | registration | 2.85 | 1.29111588 | 54.70% | 2.95532082 | 2.28036784 |
| worst regime | rebound | 0.042 | 0.0212289018 | 49.45% | 0.0213865821 | 0.0217609922 |

| Other bound | Limit | Oracle maximum | Headroom |
|---|---:|---:|---:|
| Absolute pulse | 3.1 | 2.4449872066248504 | 21.13% |
| Absolute step | 0.76 | 0.47108998303897254 | 38.01% |
| Peak count difference | 1 | 0 | 100.00% |
| Worker seconds | 570 | 4.379289054777473 | 99.23% |
| Worker KiB | 3145728 | 687416 | 78.15% |

Combined registration in ms was 1.291115884991789 for the oracle, 2.9553208232347243 for single-scale and 2.280367835363591 for multiscale against 2.85. Single-scale failed only this check.

The ±5 offset domain is an inclusive output validity rule. The reversal family deliberately reaches that boundary. It is not an error SLA.

## Repair recommendation

Reassess difficulty with a broader documented range of beat intervals and morphology, and stronger overlapping motion and missingness. Check clean decoder accuracy before choosing new limits. Repeat blind verification with both controls. This result establishes a weakness on the tested distribution only.
