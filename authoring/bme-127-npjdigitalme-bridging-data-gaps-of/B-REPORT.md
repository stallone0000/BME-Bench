# Independent four-epoch replay verification

**Ready for C.** Both Harbor 0.28.0 Docker jobs completed with zero exceptions on ARM64. The native oracle earned 1.0 and the untouched starter earned 0.0. The four required controls and the archived round-zero winner all failed.

## Public audit and independence

The 19 public hashes matched PUBLIC-HANDOFF.md. Inspection found no paper identifiers, personal or host identifiers, private paths or mirror links. The license contains generic Creative Commons references. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. The task runs an actual recurrent ICU encoder, next-hour decoder, conditional discriminator and sampler extension. The synthetic exercise measures update fidelity and makes no claim about clinical efficacy.

I moved the superseded tests aside unread. I froze all six new verifier files before opening the solution. See b-controls/blind4/blind-freeze.sha256 and the initial audit.py and watch.py there. The final freeze.sha256 includes an import namespace fix, stricter signature checking and explicit family totals and weights. Cohorts, reference implementation and numerical gates are unchanged. The native oracle and strong baseline reproduced every case score exactly after those changes.

## Hidden suite

Each family has two independently generated cohorts and weight 1/6. Even cases use 14 sources and odd cases 16. The generator shuffles admissions after assigning source and outcome. Every source has 36–48 stays. The admission, checkpoint and ranking seeds are 875341+i, 98231+i and 45912+i. The ranking audit uses exact signed squared cosine comparisons with ties, near ties, negative similarities, extreme powers of two and widths 2, 8 and 32.

| IDs | Regime | Perturbation |
|---|---|---|
| 0–1 | Shock | Transient tachycardia and falling arterial pressure |
| 2–3 | Hypoxia | Progressive desaturation and faster respiration |
| 4–5 | Renal | Rising creatinine across the first day |
| 6–7 | Fever | Oscillating temperature and heart rate |
| 8–9 | Drift | Opposing sensor trends across channels |
| 10–11 | Gaps | Carried observations and late creatinine center fill |

The worker computes all references before importing the submission. It calls the supplied recurrent model on individual prefixes, differentiates the losses at intermediate tensors and advances a separate full-bank checkpoint with alternating Adam steps. Sampling variances use the exposed rows within each outcome stratum. Momentum and accumulated error are carried over all four epochs. Each cohort must pass all four individual limits and the suite must also pass all four equally weighted pooled RMS limits.

The supervisor verifies protected file digests, stages Python source in a fresh temporary tree, ignores saved outputs and monitors process-group RSS every 100 ms with a 3 GiB limit and 565 s deadline. Tests enforce direct bases, signatures, input and checkpoint integrity, response tolerance, finite arrays, support, weight bounds and outcome mass. Unspecified malformed inputs carry no extra obligations. The shared Python interpreter checks integration but cannot prove the internal algorithm or isolate malicious interpreter modifications. No custom system-call restrictions are installed.

## Controls and native results

| Run | Reward | Pass | Fail | Failed families | Worker s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12 | 0 | 0 | 24.128 | 867.59 |
| nop | 0.0 | 0 | 12 | 6 | 9.812 | 868.11 |
| bypass | 0.0 | 0 | 12 | 6 | 9.592 | 868.54 |
| static | 0.0 | 0 | 12 | 6 | 11.121 | 868.36 |
| strong | 0.0 | 0 | 12 | 6 | 44.046 | 873.03 |
| archive | 0.0 | 0 | 12 | 6 | 45.483 | 1094.36 |

The starter raises NotImplementedError. The standalone encoder lacks the required recurrent base and fails before scoring. Static replay chooses the closest standardized response rows to each stratum centroid with equal weights. The strong control adapts the independent round-one B implementation with exact ranking and current limits. It recomputes all checkpoints, uses the full momentum quadratic, runs eight starts with fourteen support sweeps each and line-minimizes feasible pairwise transfers. Archive runs the saved round-zero winner unchanged. All three numerical controls passed the interface and conservation checks.

| Axis | Oracle | Strong | Archive | Ceiling | Oracle reserve |
|---|---:|---:|---:|---:|---:|
| Forecast RMS | 0.0781926718 | 0.2566369606 | 0.7880794819 | 0.107 | 26.923% |
| Mortality RMS | 0.1368389600 | 0.4100454994 | 1.0149139923 | 0.18725 | 26.922% |
| Calibration RMS | 0.0781937656 | 0.1620337460 | 1.3117969330 | 0.107 | 26.922% |
| Domain RMS | 0.1055583662 | 0.2576759085 | 1.2985792111 | 0.14445 | 26.924% |
| Forecast Maximum | 0.0917785436 | 0.3111775706 | 1.0847677725 | 0.128 | 28.298% |
| Mortality Maximum | 0.1606146493 | 0.5016584998 | 1.9282267848 | 0.224 | 28.297% |
| Calibration Maximum | 0.0917788488 | 0.2169262362 | 1.9305846601 | 0.128 | 28.298% |
| Domain Maximum | 0.1239039037 | 0.3530811439 | 1.6117984821 | 0.1728 | 28.296% |

Reserve is 100 × (1 − observed/ceiling). The frozen draw gives more than the preferred 24% reserve. I kept the independently drawn cohorts. Case 0 alone gives strong-control errors 0.293670316, 0.481875813, 0.186908690, 0.244307664 in table order. A separate comparison against the oracle trajectory found maximum absolute disagreement 3.33e-16 across 192 matrices. Epoch-zero error consumed at most 2.12e-08 of the allowed tolerance.

Harbor trial bme-127-npjdigitalme-bridging-da__JdiWtbZ took 24.976256 s in verification. The 600 s timeout gives 24.02× coverage. Trial bme-127-npjdigitalme-bridging-da__HmKesLF took 10.221372 s. Native receipts are in synth/b-verify-jobs/bme-127-npjdigitalme-bridging-data-gaps-of-oracle and the matching -nop directory.

## Reproduction

From the benchmark root run the following. The Harbor script replaces the two named verification jobs.

```bash
id=bme-127-npjdigitalme-bridging-data-gaps-of
b=authoring/$id/b-controls/blind4
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" strong archive static bypass
bash "$b/cross.sh"
bash "$b/harbor.sh"
docker rmi -f bmebench-b-$id:verify
python3 "$b/report.py"
```
