# Independent pulse recovery verification

**needs_a_repair** — Both classical estimators passed all 75 checks, including all 78 error comparisons. The prior winner still earns full reward. Three of five controls were rejected.

## Scope and freeze

All ten public hashes match the handoff. Public source and binary inspection found no provenance or local identifiers. The authorized imaging image inherits root and the contract requires CPU with zero GPUs. The upstream generator uses paired encoders, channel excitation, self-attention and three skip stages. The grader runs the frozen network on fresh outputs from both required hooks. The public measurement and scoring definitions were sufficient to implement the checks.

I moved earlier tests and controls aside unread. The independent verifier was complete and hashed in b-controls/frozen.sha256 before solution inspection. I used the public decoder on clean synthetic traces to select five seeds per regime from 260 proposals, favoring low clean errors and safe peaks. The selection script is b-controls/screen.py. This favors decoder-compatible morphology and may reduce difficulty. No hidden cases or thresholds were changed after baseline results.

## Workloads and scoring

The 12 equal groups cover rest, slow and rapid pulses, respiratory modulation, alternans, wrist motion, facial noise, clock reversal at the offset boundary, interrupted upstrokes, missing rebounds, sustained drift and combined stress. Nominal periods span 40–61 samples. Each record includes quantization, spatial interference, heteroscedastic noise, correlated local bursts and three shared interruptions with varying recovery. The 60 integrity checks cover amplitude, slew and peak counts. Each group and the pooled set must pass all six errors. Execution and exact replay complete the 75 cases. Early failures report only attempted checks.

A separate unprivileged worker receives only measurement arrays. The parent checks source operations and frozen hashes, validates binary replies and scores the independent decoder. Invalid shapes, complex or nonfinite results, excess offsets, crashes and timeouts fail closed. The contract defines only valid sensor inputs. Memory enforcement samples aggregate worker UID RSS every 25 ms, so brief spikes may escape and shared pages may be counted twice. This is process separation within the shared container, with no guarantee against privileged image modifications.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verify s | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 75 | 0 | 6.387696 | 0 |
| nop | 0.0 | 0 | 1 | 3.213937 | 0 |

The 600 s timeout is 93.93 times oracle verification. The worker peaked at 597440 KiB sampled RSS. Harbor logged a host-side model cost lookup fallback. The verifier uses no network services.

## Private controls

| Control | Reward | Passed | Failed | Regimes failing |
|---|---:|---:|---:|---:|
| nop | 0.0 | 0 | 1 | — |
| standalone-bypass | 0.0 | 0 | 1 | — |
| static | 0.0 | 62 | 13 | 12 |
| strong | 1.0 | 75 | 0 | 0 |
| multiscale | 1.0 | 75 | 0 | 0 |

The private scripts reuse the independent prior B controls. Nop and the standalone prediction module leave the hooks missing. Static uses weighted demixing, interpolation and zero delay. Strong uses robust spatial reweighting, bounded registration from integrated differences and sparse joint recovery with a third-difference penalty. Multiscale is the archived winner and uses several registration spans. Both avoid beat templates. Run b-controls/run.sh and b-controls/harbor.sh with Bash from the repository root.

## Error comparisons

Margins equal 100 × (1 − oracle error / limit). Worst means the largest of the twelve five-record means for each estimator independently.

| Scope | Axis | Oracle | Strong | Multiscale | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Waveform | 0.08363892335907558 | 0.08795848739655078 | 0.08778960965632322 | 0.103 | 18.80% |
| Pooled | Slope | 0.025944163781031652 | 0.02638767711144732 | 0.026383722881658547 | 0.0315 | 17.64% |
| Pooled | Spectrum | 0.03513969889888591 | 0.036424956003513566 | 0.03641679090061757 | 0.0455 | 22.77% |
| Pooled | Timing ms | 0.6615246622383627 | 0.8721814263694055 | 0.8440275101865938 | 2.38 | 72.20% |
| Pooled | Registration ms | 0.547315170748259 | 0.8326159908333219 | 0.7684530637648 | 1.68 | 67.42% |
| Pooled | Rebound | 0.021330619100556426 | 0.02143838600019502 | 0.021419262259802976 | 0.0365 | 41.56% |
| Worst group | Waveform | 0.08915925986991888 | 0.09535887387993884 | 0.09550077928503194 | 0.115 | 22.47% |
| Worst group | Slope | 0.02836669327190644 | 0.0292520370323327 | 0.02927315055614107 | 0.0375 | 24.36% |
| Worst group | Spectrum | 0.03817236419333294 | 0.03940841181067184 | 0.03942668890049067 | 0.057 | 33.03% |
| Worst group | Timing ms | 1.4814814814814814 | 1.4814814814814814 | 1.6666666666666665 | 3.5 | 57.67% |
| Worst group | Registration ms | 0.7304016658540003 | 1.1317132794687326 | 1.153209555525542 | 2.85 | 74.37% |
| Worst group | Rebound | 0.026691660013986228 | 0.026841416778008796 | 0.02684579633689067 | 0.042 | 36.45% |
| Worst record | Amplitude | 2.545841935027674 | 2.5833434587450617 | 2.5758224565070114 | 3.1 | 17.88% |
| Worst record | Slew | 0.5907715520091712 | 0.5966356485682734 | 0.5938807141454071 | 0.76 | 22.27% |
| Worst record | Peak count difference | 0.0 | 0.0 | 0.0 | 1 | 100.00% |

## Repair finding

The public model leaves burst duration, joint dropout severity and channel coherence largely unspecified. The selected realizations permit robust smoothing to pass every regime. This result applies to this independently frozen suite. Role A reported different outcomes on its own acquisition distribution. For the next round, specify quantitative stress ranges for sustained pulse-aligned corruption and simultaneous outages, then verify discrimination and clean-decoder feasibility together before release. Tightening the pooled slope limit alone leaves little room to retain 15% oracle headroom.
