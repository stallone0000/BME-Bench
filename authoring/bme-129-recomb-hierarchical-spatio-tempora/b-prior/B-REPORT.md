# Role B independent verification

**Needs Role A repair.** The direct constrained solver earned 1.0 on both cohorts. It passed all 72 individual limits and six pooled limits on each. Only three of four controls failed. No previous round was identified.

## Boundary and test design

The nine public files matched the handoff hashes. The public review found no identifying citations, account or machine identifiers, mirror URLs or internal host paths. The ARM64 neuro-signal base has default root and the Dockerfile keeps it. The CPU task performs a genuine inverse problem through the component partitions, rotary transforms, sequential scans, patch embeddings and scanner. It has no model training requirement. The contract defines the scoring formula unambiguously. It leaves the noise, erasure and covariance parameter ranges open, so independent simulations can differ markedly in difficulty.

I moved the supplied grader unopened to b-original and froze the independent implementation in b-frozen.sha256 before opening the solution. I subsequently inspected Role A's calibration and solution and wrote the controls. No threshold or fixture changed after that freeze.

The six paired regimes in cohort.py cover sinusoidal motion, brief near-saturating bursts, exact zero-to-one steps, gradual drift, irregular motion with localized activation loss, and rapid oscillation. Seeds are 930713 + 137 times the zero-based run index. Cross-system coupling changes sign, leakage drifts, packet counts span 20–32, sample counts span 5–6 and archive widths span 4–6. Pilot noise spans 0.035–0.05 and activation noise spans 0.0025–0.0032. These are easier observations than Role A's. Each run has equal weight.

The scorer generates sample-level truth independently of packet scatter pooling. It authenticates the fixed files and exact prefixes and executes a private copy of the upstream instrument for acquisition and missing-entry prediction. The contract permits alternative inversion algorithms, so the verifier cannot require a candidate-side forward call. Each process sees one fresh record. The worker checks input preservation, shape, dtype, device and finiteness. The parent reads fixed-size binary outputs, checks correlation bounds, symmetry, unit diagonals, PSD, sample rank, power and both pooled windows. No malformed input outside the public domain is required. The same-container design assumes compliance with the ban on grader access. Memory is sampled from cgroup memory.current during execution, so very brief spikes may escape detection.

## Native verification and controls

Harbor 0.28.0 Docker recorded zero exceptions in both trials. Oracle verification took 103.698256 s and nop took 6.781491 s. The 600 s timeout provides 5.79 times the oracle duration. See b-harbor.log and the task's oracle and nop jobs under synth/b-verify-jobs. The oracle row below is native. The next four are private Docker controls. The last is native nop. Source and memory are two separate checks. Failed entry points leave subsequent regimes and pooled metrics unscored and count them as failures.

| Run | Reward | Pass | Fail | Runs passed /12 | Pooled passed /6 | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 20 | 0 | 12 | 6 | 703766528 |
| nop | 0.0 | 2 | 18 | 0 | 0 | 608337920 |
| standalone | 0.0 | 2 | 18 | 0 | 0 | 608198656 |
| static | 0.0 | 2 | 18 | 0 | 0 | 664920064 |
| strong | 1.0 | 20 | 0 | 12 | 6 | 703492096 |
| native-nop | 0.0 | 2 | 18 | 0 | 0 | 608968704 |

The standalone module imported successfully but left the required entry point untouched. The static solver used rank-one signs of packet mean gradients and constant power 0.5. Both it and the strong solver used independently coded scatter pooling. The strong solver uses conditional Gaussian interpolation from means and pilots, orthonormal zero-mean sample contrasts, exact column normalization and joint L-BFGS-B with box constraints on motion. It optimizes both observed activation residuals, pilot residuals and the temporal quadratic penalty with 200 regularized and 350 full-precision iterations. It needs no relaxed covariance fit or hidden constants.

## Independent cohort

Margins use 100 times one minus error divided by ceiling. Tables show 12 significant digits. Full values are retained in results.json and the reference logs.

| Axis | Oracle | Strong | Ceiling | Oracle margin |
|---|---:|---:|---:|---:|
| Short pool | 0.0036007648198 | 0.00343770864476 | 0.0356 | 89.89% |
| Short max | 0.00605622828394 | 0.00511519400403 | 0.0476 | 87.28% |
| Archive pool | 0.00067627256627 | 0.000655728190958 | 0.0124 | 94.55% |
| Archive max | 0.000924784832735 | 0.000778776507378 | 0.0162 | 94.29% |
| Change pool | 0.00456343575889 | 0.00434802023573 | 0.0404 | 88.70% |
| Change max | 0.00796029256038 | 0.00670351565783 | 0.0542 | 85.31% |
| System pool | 0.00138715350451 | 0.0013132291034 | 0.015 | 90.75% |
| System max | 0.00220850899724 | 0.00174967532905 | 0.0207 | 89.33% |
| Missing pool | 0.000667814552052 | 0.000634958421436 | 0.00963 | 93.07% |
| Missing max | 0.000885914152111 | 0.000719393347938 | 0.01315 | 93.26% |
| Motion pool | 0.00213575191132 | 0.00140117177823 | 0.0201 | 89.37% |
| Motion max | 0.00420683950965 | 0.00180078586426 | 0.02725 | 84.56% |

## Preserved Role A distribution

Both manual Docker runs scored 1.0. All 72 per-regime comparisons and all six pooled comparisons passed in each run. Full precision data are in b-reference-oracle.log and b-reference-strong.log.

| Axis | Oracle | Strong | Ceiling | Oracle margin |
|---|---:|---:|---:|---:|
| Short pooled | 0.0294134478561 | 0.0299225942418 | 0.0356 | 17.38% |
| Short worst | 0.0393717198027 | 0.0392876120809 | 0.0476 | 17.29% |
| Archive pooled | 0.0102676537163 | 0.0103794127841 | 0.0124 | 17.20% |
| Archive worst | 0.0134049995593 | 0.0143629720043 | 0.0162 | 17.25% |
| Change pooled | 0.033392680715 | 0.0340800313187 | 0.0404 | 17.34% |
| Change worst | 0.044831679733 | 0.04486633573 | 0.0542 | 17.28% |
| System pooled | 0.0123753768125 | 0.0127516160601 | 0.015 | 17.50% |
| System worst | 0.0170957525026 | 0.017915089956 | 0.0207 | 17.41% |
| Missing pooled | 0.00796186549507 | 0.00807061287659 | 0.00963 | 17.32% |
| Missing worst | 0.010865726856 | 0.0117600865793 | 0.01315 | 17.37% |
| Motion pooled | 0.0166022200098 | 0.0167268403914 | 0.0201 | 17.40% |
| Motion worst | 0.0225241307543 | 0.022649651107 | 0.02725 | 17.34% |

## Counterexample and repair

Run from the benchmark root. The final manual replay uses the preserved Role A grader. To reproduce the paired oracle measurement replace the control installation with sh /solution/solve.sh and mount the task solution directory at /solution read-only.

```bash
id=bme-129-recomb-hierarchical-spatio-tempora
a=$PWD/authoring/$id
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$a/b-controls/run.sh" nop standalone static strong
docker run --rm --network none --cpus 2 --memory=3g \
  -v "$a/b-original:/tests:ro" -v "$a/b-controls:/controls:ro" \
  bmebench-b-$id:verify bash -ec 'bash /controls/install.sh strong; /tests/test.sh; cat /logs/verifier/reward.txt'
docker rmi -f bmebench-b-$id:verify || true
```

The strong control beats the oracle on every independent pooled and maximum error. Even on the original calibration, every strong error is below the corresponding oracle error divided by 0.85. Tightening these ceilings alone cannot reject this control while retaining 15% oracle margin. Recalibrate the inverse problem against b-controls/strong, specify realistic noise and mask ranges for blind generation, and demonstrate separation on at least two axes or regimes while preserving oracle headroom. Retain the passing solver as a regression control.
