# Independent replay verification

The public SHA-256 manifest matched. I found no identifying paper, host, user, path or mirror strings. The authorized arm64 neuro-signal base inherits root. The task operates on the actual recurrent ICU model and both auxiliary networks. The contract specifies the source tie order, losses, support, tolerances and scoring unambiguously.

## Role C import repair

The previous grader resolved a public import of `bank` through the submission directory. A permitted helper could replace the reference module or prevent startup. The grader now loads the sibling file by absolute path under `_replay_verifier_bank`. The worker starts with Python isolated mode so the tests directory stays off the ordinary module search path. The workspace remains available for candidate imports.

I checked the original five hashes, recorded the pre-repair responses, froze the repaired files in `b-controls/freeze` before opening the solution, then rechecked all five hashes after replay. Only grade.py and supervise.py changed. The generator, thresholds and cases are unchanged.

The private regression in `b-controls/collision` records the 48 reference matrix hashes and the centroid control's complete case results. The original, clean and helper snapshots were byte-identical (SHA-256 `60c38648244f339e07dac72c4cbbb50fdea4f3bf6cc6aa4b42473fd0956920b0`). The helper variant imports and calls `source_ids` from the workspace's bank.py. A second regression ran the full test.sh with the oracle importing `source_count` from its own bank.py. It passed 12/12 with identical scores to the original native oracle. Only sampled RSS was excluded from that comparison.

## Workloads and audit

Each family has an early and a late disturbance. The generator uses seeds 730901 + 101i for admissions and 54321 + 73i for network initialization. The six families model low perfusion, oxygen desaturation, rising creatinine, fever, progressive sensor drift and monitor gaps with within-stay fills. Each cohort shuffles 16 sources with 40–48 admissions each. This exercises large support searches. Smaller source counts are outside this sample. Embeddings span widths 2, 13 and 32 with duplicate target-direction vectors. One source has exactly 15% mortality.

The worker checks locked files, class bases and interfaces. It loads a fresh checkpoint into the extension and compares its outputs to an independent unmodified network. The audit runs all 24 prefixes, computes decoder and binary-loss derivatives analytically, and differentiates through both critic inputs and the first preactivation. It checks shape, dtype, finiteness, model and input values, support, bounds and event mass before computing vector discrepancies on the independent matrices. Invalid outputs fail. The contract specifies no behavior for invalid input cohorts.

A new temporary directory holds each run. The supervisor samples process-group RSS every 100 ms and enforces 3 GiB and a 565 s worker cutoff. Sampling may miss shorter peaks or double-count shared pages. Candidate code shares the interpreter with the audit as specified. These checks detect ordinary bypasses and are not a security sandbox.

## Native Harbor 0.28.0

| Agent | Pass | Fail | Reward | Verify seconds | Peak RSS bytes | Exceptions |
|---|---:|---:|---:|---:|---:|---:|
| Oracle `rQ7LZxt` | 12 | 0 | 1.0 | 14.318914 | 939257856 | 0 |
| Nop `4DYHiRr` | 0 | 12 | 0.0 | 8.520124 | 895901696 | 0 |

The 600 s budget is 41.90 times the oracle verification duration. Both native reward files matched the trial summaries. The job directories use the task ID with -oracle and -nop under `synth/b-verify-jobs`.

## Limits

Headroom is one minus the oracle value divided by the ceiling. All margins exceed the preferred 15–24% band. I retained the blind workloads and public limits after freeze.

| Measure | Oracle `rQ7LZxt` | Strong | Ceiling | Headroom | Strong individual violations |
|---|---:|---:|---:|---:|---:|
| forecast RMS | 0.0081567351 | 0.0485986506 | 0.0220 | 62.92% | — |
| forecast max | 0.0133385470 | 0.0686638674 | 0.0375 | 64.43% | 11 |
| mortality RMS | 0.0141450859 | 0.0930975962 | 0.0440 | 67.85% | — |
| mortality max | 0.0211907147 | 0.1400585532 | 0.0630 | 66.36% | 11 |
| calibration RMS | 0.0071746760 | 0.0273909657 | 0.0245 | 70.72% | — |
| calibration max | 0.0099060555 | 0.0513707262 | 0.0418 | 76.30% | 1 |
| domain RMS | 0.0093411304 | 0.0309594154 | 0.0192 | 51.35% | — |
| domain max | 0.0176259355 | 0.0695273641 | 0.0330 | 46.59% | 2 |

## Private discrimination controls

| Control | Pass | Fail | Reward | Failure |
|---|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | Unimplemented starter |
| bypass | 0 | 12 | 0.0 | Standalone classes rejected at base check before scoring |
| naive | 0 | 12 | 0.0 | Forecast centroid selection with equal within-stratum weights fails all four axes |
| strong | 0 | 12 | 0.0 | All six families fail and all four pooled limits are exceeded |

The strong control computes the exact gradients and searches globally across all same-stratum single swaps with ten deterministic starts. It alternates fixed-weight exchanges with constrained SLSQP weight optimization, retaining the best combined maximum and Euclidean normalized residual. Both numerical controls passed the interface, derivative and distribution checks in every cohort. No earlier round archive was present.

To reproduce, run the following from the repository root. The Harbor script replaces the two named jobs.

```bash
id=bme-127-npjdigitalme-bridging-data-gaps-of
b=authoring/$id/b-controls
docker build -t bmebench-b-$id:verify tasks/$id/environment
for control in nop bypass naive strong
do
    bash "$b/run.sh" "$control"
done
bash "$b/collision/run.sh"
bash "$b/collision/oracle.sh"
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
```
