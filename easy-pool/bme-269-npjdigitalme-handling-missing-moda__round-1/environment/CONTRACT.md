# Paired transfer audit for a frozen survival service

## Clinical and measurement setting

Each synthetic record describes one patient at treatment start for stage II–III lung cancer. The three streams in order are clinical summaries (reserve, comorbidity, extent), planning CT (burden and texture) and biopsy slide (microscopic phenotype). Each has 16 continuous, dimensionless descriptors standardized in a central system. Larger values tend to indicate adverse profiles. Column numbers have no correspondence across streams. There is no spatial grid. Biology includes both common and stream-specific variation. Each stream has a few dominant factors plus small coordinate-specific variation. The relative prevalence, mean and covariance of these factors can shift between cohorts.

A center uses two versions of a local feature pipeline. One unobserved version applies to all streams of a given profile. Both versions occur in the paired quality-control panel and in both patient cohorts. Version prevalence can change sharply and can depend on disease severity in patients. No version labels, patient matches to panel rows or other metadata are available.

Within a version, local readings can have channel offsets and a linear transformation of the central channels within each stream, including off-diagonal mixing. These effects are stable for that center and version. Additive technical variation shared across streams within a profile can have version-dependent strength. Individual readings also have moderate measurement noise and occasional gross signed extraction errors, including bursts affecting multiple coordinates. Panel and patient readings can have different failure rates. These mechanisms apply to local measurements only. A faulty reading is still observed. Loss of individual coordinates and of entire imaging streams can depend on severity or version. The clinical stream is always represented.

## Submission and execution

Edit `survival.py` in the workspace. Local Python helpers are allowed. The evaluator imports the module directly. Keep `backbone.py` byte-identical and leave its behavior unchanged. Use only the supplied arguments, fixed public code and installed CPU libraries. No network, external data, devices for acceleration, stored answers, grader access, process manipulation or cross-call information. Use deterministic functions. Repeating a call after other centers must give the same support and values within absolute tolerance 1e-12, with no relative tolerance.

Array inputs are separately allocated, read-only, C-contiguous NumPy float64. Preserve their contents. All indexing starts at zero. Six hidden regimes each contain four independent centers. The audit makes one restoration and one calibration per center plus one repeated center, and checks the supplied loss. A restoration with the single-stream interface below consists of three calls. Each center has its own processing parameters, panel, subjects and outcomes.

Run offline on two CPU cores. The summed Linux peak RSS of the grader and its candidate worker must be at most 3072 MiB, including libraries. The container has 4096 MiB. The verifier allows at most 550 seconds of wall time from startup through worker exit, including imports, generation and scoring. A 560 second subprocess guard and a 600 second outer timeout apply. The optional public smoke check uses tiny arrays and only exercises the interface.

## Restore observed measurements

`restore_joint(central, local, x) -> y` receives two complete (512,3,16) arrays of paired panel measurements and a (2560,3,16) array of local patient measurements. The panel arrays align by profile, stream and coordinate. For patients the first 1024 rows are historical and the remaining 1536 are disjoint evaluation subjects. Within each cohort row order has no temporal meaning. All unlabeled measurements, including the other observed streams of the same patient, are available together. No outcomes are available during restoration.

Return a NumPy float64 array with exactly the shape, order and NaN mask of x. Every observed cell must be finite in [-12,12]. Never fill an unavailable cell or delete a patient. If the module omits `restore_joint` entirely, the evaluator instead calls `restore(central, local, x)` separately for each stream with axis 1 removed, subject to the same output rules, then stacks results on axis 1.

The supplied `MultimodalSurvivalLearner.scores` produces a scalar log-risk index per row. Missing coordinates are masked and absent branches have a zero representation. Higher scores indicate greater modeled hazard.

## Calibrate the site

`CoxLoss().calibrate(score, labels) -> (b, h)` receives the restored historical scores (1024,) and aligned labels (1024,2). Column 0 is 1 for observed death and 0 for right censoring. Column 1 is elapsed time in integer months 1 through 72. Everyone enters at month zero. Status is determined before rounding up follow-up to whole months. There is at least one death by month 12. There is no left truncation or competing event.

For an index vector v, let E contain historical deaths, t be the recorded months and

    D(i, a, v) = sum over historical j with t[j] >= t[i] of exp(a v[j])
    L(a, v) = mean over i in E of (log D(i, a, v) − a v[i]).

All deaths in a month use the same risk set including that month's censorings. Keep CoxLoss a torch.nn.Module whose forward and neg_par_log_likelihood give L(1,v) for float64 tensor inputs, checked on a 64-row historical subset to absolute tolerance 1e-10.

Return a real scalar b minimizing L(a, score) on [0.25,2] and a real vector h of shape (3,) at horizons u = (12,36,60) months. Use the smaller minimizer in a tie. The uncentered baseline cumulative hazard h[k] is the sum over deaths i with t[i] <= u[k] of 1 / D(i,b,score). Each parameter must agree within absolute tolerance 1e-5 and satisfy 0.25 <= b <= 2 and 0 < h[0] <= h[1] <= h[2] <= 20. Survival at index s is exp(−h[k] exp(b s)), finite, in [0,1] and nonincreasing with horizon.

## Paired reference and five errors

The grader replays the frozen model on hidden central patient measurements z with exactly the same missingness as x. Write r for these indices and s for the indices from y. Reference parameters B,H use the identical calibration definition on historical r and the same labels. All means are arithmetic and all averaging sets are nonempty. Lower errors are better.

1. **Preserve** is mean |y−z| over observed cells without a gross extraction error. These readings still include ordinary local processing effects.
2. **Repair** is mean |y−z| over observed cells with a gross extraction error. The hidden indicator records application of the sparse or burst fault, independent of its net effect on the reading. Both descriptor errors pool cells across all patients and streams within a center.
3. **Order** uses all ordered historical pairs (i,j) with i in E and t[i] < t[j]. Compute the center mean of (0.5 × (sign(s[i]−s[j]) − sign(r[i]−r[j])))². Exact ties have sign zero. The square root is applied at regime level below.
4. **Survival** uses evaluation subjects. Let e[i,k] be survival from s,b,h minus survival from r,B,H. Average |e[i,k]| + max(w[k] e[i,k],0) over all subjects and horizons with w = (1,0,−1). This doubles the cost of missing early mortality and overstating late mortality.
5. **Withdrawal** measures reliance on each branch after restoration. For stream m include evaluation subjects with at least one observed entry there and at least one elsewhere. Replace that entire stream by NaNs on both sides and recompute frozen indices s⁻ and r⁻. Keep other descriptors and calibration fixed. Average |b(s−s⁻) − B(r−r⁻)| over eligible subjects, then average the three stream means equally.

For each regime average its four center results equally, then take the square root of the Order component only. Pooled results average the six resulting vectors equally. Both limits below apply to unrounded values. The second limit applies separately to each regime, equivalently to the coordinatewise maximum.

| Error | Pooled ≤ | Every regime ≤ |
|---|---:|---:|
| Preserve | 0.07060 | 0.08200 |
| Repair | 0.10100 | 0.12200 |
| Order | 0.15250 | 0.16700 |
| Survival | 0.01220 | 0.01730 |
| Withdrawal | 0.02430 | 0.03580 |

Reward is 1.0 only if all limits and interface, execution, integrity and resource requirements hold. Any violation, exception or timeout gives 0.0.
