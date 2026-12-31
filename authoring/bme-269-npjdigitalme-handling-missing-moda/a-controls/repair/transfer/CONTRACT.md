# Paired transfer audit for a frozen survival service

## Clinical and measurement setting

Each synthetic record describes one patient at treatment start for stage II–III lung cancer. The three streams in order are clinical summaries (reserve, comorbidity, extent), planning CT (burden and texture) and biopsy slide (microscopic phenotype). Each has 16 continuous, dimensionless descriptors standardized in a central system. Larger values tend to indicate adverse profiles. Column numbers have no correspondence across streams. There is no spatial grid. Biology includes both common and stream-specific variation. Each stream has a few dominant factors plus small coordinate-specific variation. The relative prevalence, mean and covariance of these factors can shift between cohorts.

A genuine focal deviation can occur in one descriptor per stream, in both panel and patient records. This signed change is part of the central measurement. Its magnitude can overlap that of a gross extraction error. It can occur in an otherwise unremarkable profile, in a subsequently masked coordinate or alongside a fault.

A center runs two versions of its local processing software. One unobserved version applies to all streams in a profile. Both versions occur in the paired quality-control panel and both patient cohorts. Prevalence can shift by export batch and can depend on severity. Referral severity also varies across batches. There are no version labels or panel-to-patient matches.

The local processing stages, in order, are as follows.

* Within each version and stream a stable affine map mixes the 16 central descriptors, including any focal deviation. The map has typically larger positive diagonal entries and off-diagonal mixing. Two shared technical factors per profile add variation across streams with version-specific loadings. Individual readings also have moderate noise.
* Gross extraction errors add signed shifts to individual local channels. Some failures occur in bursts affecting several coordinates in a stream. Panel and patient fault rates can differ. A fault remains an observed measurement unless it is independently masked by the availability process.
* Each export batch applies its own positive gain and offset per channel. These unknown settings apply equally to both versions, to the paired local panel and to patient exports in that batch. Settings can jump between successive batches.
* Patient data can lack individual coordinates or whole imaging streams depending on severity and version. At least eight clinical coordinates remain. A present imaging stream retains at least four coordinates.

The four stress families emphasize referral shifts, normalization changes, contamination and attrition respectively. Within each family, centers cover three acquisition settings. These include routine transfers, noisier readings with more frequent focal findings, and stronger shared drift with less distinctive mixing and more extraction bursts. All mechanisms remain active together. Exact coefficients, realized effects, frequencies and random draws are hidden.

## Submission and execution

Edit `survival.py` in the workspace. Local Python helpers are allowed. The evaluator imports the module directly. Keep `backbone.py` byte-identical and leave its behavior unchanged. Use only the supplied arguments, fixed public code and installed CPU libraries. No network, external data, devices for acceleration, stored answers, grader access, process manipulation or cross-call information. Use deterministic functions. Repeating a call after other centers must give the same support and values within absolute tolerance 1e-12, with no relative tolerance.

Array inputs are separately allocated, read-only, C-contiguous NumPy float64. Preserve their contents. All indexing starts at zero. Each of the four families contains eight independent centers across its three settings, for 12 distinct stress conditions in total. The four families are the reporting and scoring regimes. The audit makes one restoration and one calibration per center plus one repeated center, and checks the supplied loss. A restoration with the single-stream interface below consists of three calls. Each center has its own processing parameters, panel, subjects and outcomes.

Run offline on two CPU cores. The summed Linux peak RSS of the grader and its candidate worker must be at most 3072 MiB, including libraries. The container has 4096 MiB. The verifier allows at most 550 seconds of wall time from startup through worker exit, including imports, generation and scoring. The worker must exit normally within 10 seconds of shutdown. A 560 second subprocess guard and a 600 second outer timeout apply. The optional public smoke check uses tiny arrays and only exercises the interface.

## Restore observed measurements

`restore_joint(central, local, x) -> y` receives two complete (800,3,16) arrays of paired panel measurements and a (2560,3,16) array of local patient measurements. The panel arrays align by profile, stream and coordinate. For patients the first 1024 rows are historical and the remaining 1536 are disjoint evaluation subjects. There are 20 consecutive export batches. Batch j contains panel rows [40j,40(j+1)) and patient rows [128j,128(j+1)). Patient indices run continuously across the cohort boundary. The historical cohort ends after batch 7. No row crosses an export boundary, and no padding applies. Row order within a batch has no temporal meaning. All unlabeled measurements, including the other observed streams of the same patient, are available together. No outcomes are available during restoration.

Return a NumPy float64 array with exactly the shape, order and NaN mask of x. Every observed cell must be finite in [-12,12]. Never fill an unavailable cell or delete a patient. If the module omits `restore_joint` entirely, the evaluator instead calls `restore(central, local, x)` separately for each stream with axis 1 removed, subject to the same output rules, then stacks results on axis 1.

The supplied `MultimodalSurvivalLearner.scores` produces a scalar log-risk index per row. Missing coordinates are masked and absent branches have a zero representation. Higher scores indicate greater modeled hazard.

## Calibrate the site

`CoxLoss().calibrate(score, labels) -> (b, h)` receives the restored historical scores (1024,) and aligned labels (1024,2). Column 0 is 1 for observed death and 0 for right censoring. Column 1 is elapsed time in integer months 1 through 72. Everyone enters at month zero. Status is determined before rounding up follow-up to whole months. There is at least one death by month 12. There is no left truncation or competing event.

For an index vector v, let E contain historical deaths, t be the recorded months and

    D(i, a, v) = sum over historical j with t[j] >= t[i] of exp(a v[j])
    L(a, v) = mean over i in E of (log D(i, a, v) − a v[i]).

All deaths in a month use the same risk set including that month's censorings. Keep CoxLoss a torch.nn.Module whose forward and neg_par_log_likelihood each return a one-element torch tensor giving L(1,v) for float64 tensor inputs of shapes (64,) and (64,2), checked on a 64-row historical subset with scores from the uncorrected local descriptors to absolute tolerance 1e-10. The subset contains a death.

Return a tuple or list (b,h) containing a real scalar b minimizing L(a, score) on [0.25,2] and a real vector h of shape (3,) at horizons u = (12,36,60) months. Use the smaller minimizer in a tie. The uncentered baseline cumulative hazard h[k] is the sum over deaths i with t[i] <= u[k] of 1 / D(i,b,score). Each parameter must agree within absolute tolerance 1e-5 and satisfy 0.25 <= b <= 2 and 0 < h[0] <= h[1] <= h[2] <= 20. Survival at index s is exp(−h[k] exp(b s)), finite, in [0,1] and nonincreasing with horizon.

## Paired reference and five errors

The grader replays the frozen model on hidden central patient measurements z with exactly the same missingness as x. Write r for these indices and s for the indices from y. Reference parameters B,H use the identical calibration definition on historical r and the same labels. All means are arithmetic and all averaging sets are nonempty. Lower errors are better.

The first three errors pool observed cells across all patients and streams within a center. A focal label marks the changed central coordinate only. A fault label marks a local coordinate hit by a sparse or burst extraction error, regardless of net amplitude. A fault takes precedence when both labels apply at the same index.

1. **Preserve** is mean |y−z| on cells with neither label.
2. **Repair** is mean |y−z| on cells with a fault.
3. **Focal** is mean |y−z| on cells with a focal deviation and no fault.
4. **Survival** uses evaluation subjects. Let e[i,k] be survival from s,b,h minus survival from r,B,H. Average |e[i,k]| + max(w[k] e[i,k],0) over all subjects and horizons with w = (1,0,−1). This doubles the cost of missing early mortality and overstating late mortality.
5. **Withdrawal** measures reliance on each branch after restoration. For stream m include evaluation subjects with at least one observed entry there and at least one elsewhere. Replace that entire stream by NaNs on both sides and recompute frozen indices s⁻ and r⁻. Keep other descriptors and calibration fixed. Average |b(s−s⁻) − B(r−r⁻)| over eligible subjects, then average the three stream means equally.

For each regime average its eight center results equally. Pooled results average the four regime vectors equally. All limits apply simultaneously to unrounded values. Each error must be less than or equal to the corresponding entry in its row.

| Maximum error | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.05782 | 0.16450 | 0.11680 | 0.01181 | 0.02583 |
| Referral | 0.05491 | 0.15450 | 0.09700 | 0.00996 | 0.02357 |
| Normalization | 0.05188 | 0.14400 | 0.08900 | 0.01045 | 0.02217 |
| Contamination | 0.06416 | 0.18882 | 0.15100 | 0.01506 | 0.03200 |
| Attrition | 0.06033 | 0.17700 | 0.13678 | 0.01214 | 0.02579 |

Reward is 1.0 only if all limits and interface, execution, integrity and resource requirements hold. Any violation, exception or timeout gives 0.0.
