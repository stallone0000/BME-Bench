# Round 2 engineering report

## Task and provenance

One offline CPU inverse problem on the ARM64 imaging base. I read the previous B report before editing. The previous B and C reports and statuses are historical. Only the current task and PUBLIC-HANDOFF.md describe the public interface. See PROVENANCE.md for the pinned release, paper and attribution boundary. The protocol is a synthetic scanner stress test, with no clinical validation claim or live Round 2 solver trial.

The ported volumetric traversal, independent precision derivatives, normalized ED control field and full 3D Gaussian covariance remain in the fit and in the audit. Round 2 retains the supplied render and backward ABI and fit signature. The task uses seven frames, 120 myocardial packets in five rings and two transmural layers, 18 controls and a 12 × 32 × 32 grid. The smaller grid makes room for the coupled scanner physics and high-precision optimization within the two-CPU budget. A shape relaxation state shares delayed activation with displacement. The two-pool preparation step acts on the entire deformed Gaussian. Pulse errors propagate through longitudinal exchange even when planes are absent. Distinct time kernels feed the even and odd row frequencies. Gain, paired-slice leakage, ghosting, spikes and missing data follow in that order.

The determinant certificate checks cubic extrema along every segment at every material center including closure. This is a local volume guard on the specified paths. It makes no global injectivity claim. Isochoric intrinsic shape and 1/J density conserve the full Gaussian spin integral before finite support clipping. Five unweighted pooled limits and twenty independent protocol limits apply simultaneously. Q measures the masked energy of the complete known line and slice response. The limits apply to raw measured errors with no baseline subtraction or error floor.

## Round 1 replay

The trial in HARBOR-SOL62M-R1.json had no final workspace export. The replay under a-controls/r1_winner uses both initial writes, two sed operations at event 82, both patches at event 151, the later patches and the final sed correction. Final file lengths match event 393. Source hashes are in its README and both run directories. The trial used the same code sizes and immutable binding hashes. The original verifier returned **1.0, 86/86** in 400.306 s. All case records except the resource timing record reproduced exactly. This includes native errors and all stored accuracy values.

The unchanged solver uses analytic native linearization, full-sequence Gauss–Newton updates, adaptive motion priors and fitted ghost shifts. Its single center-sampled pool and single temporal mix cannot describe the new acquisition. On Round 2 it completed 24 sequences with at least 714 public native calls per sequence. It failed 25 of 25 accuracy checks. No return-format adapter was used.

## Self-adversarial controls

Each row is a fresh Docker run on the same hidden development panel. Failure counts are in exchange, interleaving, leakage, dropout and pooled order. The last columns are raw pooled errors.

| Control | Reward | Checks passed | Failed axes | Seconds | Tracking | Shape | J | V | Velocity |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r1_winner | 0.0 | 61/86 | 5, 5, 5, 5, 5 | 324.728 | 1.0095616 | 0.069214377 | 0.052893951 | 0.037534798 | 9.397628 |
| strong_competent_baseline | 0.0 | 61/86 | 5, 5, 5, 5, 5 | 175.366 | 0.057582754 | 0.0043099123 | 0.002622792 | 0.0019424541 | 0.54338723 |
| decoupled_or_static | 0.0 | 61/86 | 5, 5, 5, 5, 5 | 245.440 | 1.0451649 | 0.094415942 | 0.050394295 | 0.043843474 | 9.3247838 |
| standalone_bypass | 0.0 | 60/86 | 5, 5, 5, 5, 5 | 3.265 | 3.215844 | 0.094415942 | 0.19230591 | 0.10892192 | 12.839889 |
| nop | 0.0 | 32/86 | 5, 5, 5, 5, 5 | 2.870 | 3.2721649 | 0.094415942 | 0.19230591 | 0.116586 | 11.651739 |

* The upgraded strong baseline optimizes full frame-wise geometric degrees of freedom with a spatial kernel, acceleration penalty, full analytic acquisition and preparation adjoints, transmit errors, both receive terms, robust ghost identification, fitted amplitudes and impulse rejection. It uses up to 277 iterations. The critical difference is its generic motion regularization in place of a shared activation and mechanical relaxation model.
* The decoupled control fits motion and gain with calibration fixed and unit intrinsic shape. Its center-pulse and single-exposure model is inherited from the previous round.
* The standalone control uses masked, smoothed 3D phase correlation and subvoxel interpolation. Its C++ derivative is repaired, but the estimate never uses the handle.
* The no-op is the untouched build context.

## Reference and execution

The solution fits independent regional onset times, peak motion in physical coordinates, a free translation per frame and two coordinates of a trace-free peak log shape. Its soft anatomical prior separates local wall directions and permits delayed weak sectors. It integrates the shape response and propagates both pools through every pulse. The objective differentiates through visibility, advection, covariance, density, preparation, segmented exposure and coupled receiver terms. It uses half-grid row rolls for the even and odd projections. The generator independently selects Fourier lines. A robust initial fit locates ghosts and rejects spikes before joint refinement. Neither the oracle nor controls read seeds, verifier files or truth arrays.

| Run | Reward | Checks | Verifier s | Worker s | Worker MiB | 1200 s factor | Margin range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dev1 | 1.0 | 86/86 | 125.236 | 124.058 | 114.87 | 9.58× | 15.863–22.462% |
| dev2 | 1.0 | 86/86 | 134.886 | 133.001 | 114.23 | 8.90× | 15.863–22.462% |
| fresh1 | 1.0 | 86/86 | 122.716 | 120.971 | 114.83 | 9.78× | 15.189–22.845% |
| fresh2 | 1.0 | 86/86 | 136.891 | 134.475 | 114.61 | 8.77× | 15.189–22.845% |

The smallest worker margin was 8.48×. Peak worker RSS was 114.87 MiB. Numerical cases including scores, native errors, safety ranges and deterministic repeat checks matched exactly across paired container reruns. The observed closed-path determinant range was [0.6192556, 1]. The maximum intrinsic product error was 2.22e-16. See runs/r2/differential2.log and audit.log for the analytic gradient, off-grid extrema, mass and response checks.

## Accuracy audit

Headroom is 100 × (1 − value/ceiling), computed before rounding. All 25 comparisons use identical limits in development and paired validation.

| Regime | Axis | Limit | Dev | Dev margin | Fresh | Fresh margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exchange | tracking | 0.0164 | 0.013179696 | 19.636% | 0.012960042 | 20.975% |
| Exchange | intrinsic_shape | 0.00127 | 0.0010096961 | 20.496% | 0.001024287 | 19.347% |
| Exchange | volume_ratio | 0.000595 | 0.00050061676 | 15.863% | 0.00048170909 | 19.040% |
| Exchange | reconstruction | 0.00065 | 0.00052388451 | 19.402% | 0.00051942368 | 20.089% |
| Exchange | velocity | 0.107 | 0.084512847 | 21.016% | 0.082555678 | 22.845% |
| Interleaving | tracking | 0.0148 | 0.011838033 | 20.013% | 0.012448174 | 15.891% |
| Interleaving | intrinsic_shape | 0.00122 | 0.00097924089 | 19.734% | 0.00095773707 | 21.497% |
| Interleaving | volume_ratio | 0.00054 | 0.00043457885 | 19.522% | 0.00043609238 | 19.242% |
| Interleaving | reconstruction | 0.000585 | 0.00046731047 | 20.118% | 0.00047075331 | 19.529% |
| Interleaving | velocity | 0.11 | 0.090931333 | 17.335% | 0.093292437 | 15.189% |
| Leakage | tracking | 0.0171 | 0.013772036 | 19.462% | 0.014004635 | 18.102% |
| Leakage | intrinsic_shape | 0.00136 | 0.0011072991 | 18.581% | 0.0010909879 | 19.780% |
| Leakage | volume_ratio | 0.00064 | 0.00049624488 | 22.462% | 0.00050968783 | 20.361% |
| Leakage | reconstruction | 0.0007 | 0.00055955009 | 20.064% | 0.00056174277 | 19.751% |
| Leakage | velocity | 0.118 | 0.094894574 | 19.581% | 0.097757543 | 17.155% |
| Dropout | tracking | 0.017 | 0.013560468 | 20.233% | 0.013819382 | 18.710% |
| Dropout | intrinsic_shape | 0.00134 | 0.0010714788 | 20.039% | 0.001085434 | 18.997% |
| Dropout | volume_ratio | 0.00064 | 0.000523234 | 18.245% | 0.00053532213 | 16.356% |
| Dropout | reconstruction | 0.00068 | 0.00054236871 | 20.240% | 0.00054635609 | 19.654% |
| Dropout | velocity | 0.109 | 0.084598192 | 22.387% | 0.091179155 | 16.349% |
| Pooled | tracking | 0.0293 | 0.023522076 | 19.720% | 0.02393585 | 18.308% |
| Pooled | intrinsic_shape | 0.00233 | 0.0018674469 | 19.852% | 0.0018657827 | 19.923% |
| Pooled | volume_ratio | 0.00108 | 0.00087184445 | 19.274% | 0.00087696369 | 18.800% |
| Pooled | reconstruction | 0.00118 | 0.00094561227 | 19.863% | 0.00094752748 | 19.701% |
| Pooled | velocity | 0.199 | 0.15872169 | 20.240% | 0.16342898 | 17.875% |

## Calibration and validation design

Verification ran on Linux ARM64 in the specified offline two-CPU Docker configuration. The launcher passes the four thread environment flags at two. The task's worker uses single-threaded BLAS. The public smoke is the only check in the image. The independent hidden reference is compiled outside the worker. Only non-object numerical arrays and JSON metadata return to the evaluator. Native output and input integrity are checked both in separate probes and on all 168 fitted frames. The submitted fit sees only the case arrays and monitored library. Worker isolation and monitoring are functional safeguards for normal submissions, not a security boundary against hostile native code.

The initial acquisition fit mistook shifted residuals for ghosts. Pilot logs calibration and cal2 record those failures. The solver now compares robust residual costs with and without an actual scaled roll. A first resampled suite under trial1 (root 2712649578) then scored 0.0, missing four accuracy checks on the early thresholds. The original one-pool controls under preliminary used this earlier suite. Subsequent calibration added a soft anatomical prior, separated scanner variation from reference-object variation and tested additional iterations. Under the shorter optimization the interleaving velocity statistic differed by 25.9% across the paired scanner pilots. With the final iteration budget the corresponding difference fell to 5.6%. The converged and converged2 pilots use scanner seeds 48201765 and 7854320. Their error measurements set the final 25 absolute limits. The earlier exploratory suites are retained for audit. No failed pilot counts as a final validation pass.

The deterministic graded suite uses a panel of 24 synthetic reference objects drawn from three development roots in round-robin order within each protocol. The matched scanner holdout fixes the reference objects, mechanics, pulse schedule, sampling mask and additive thermal-noise field. The new independent scanner seed redraws transmit errors, receiver drift, signed slice leakage, ghost occurrence, directions, scales and impulse contamination. The holdout tests scanner robustness conditional on these objects. No estimation state or data are shared across solves. Audit fingerprints confirm all 24 measured volumes and all three hidden scanner histories changed. A separate population test changes every random root, including anatomy, contraction, timing, mask, thermal field and scanner, to check transfer to new objects. Its outcome is reported separately below.

### Independent checks

After freezing both source and limits, the matched scanner seed was drawn from OS randomness. Development used 48201765 and validation used 3557438407. No holdout scores were used to change the limits. I also ran two extra transfer checks. Each retains the same 24-case size, both aggregations, original 25 ceilings, build and worker. Both extra suites were run twice with identical numerical results. The first changes every panel root. The second changes regional peak displacement and log shape by independent factors in [0.9,1.1] and contrast by factors in [0.94,1.06] at fixed anatomy, with a new scanner draw. The latter preserves calibration error relative to contrast before clipping.

| Additional run | Checks | Reward | Verifier s | Pooled margin range | All 25 margins |
| --- | ---: | ---: | ---: | --- | --- |
| population | 86/86 | 1.0 | 133.986 | 17.628–22.811% | 12.223–28.121% |
| population2 | 86/86 | 1.0 | 142.765 | 17.628–22.811% | 12.223–28.121% |
| transfer | 86/86 | 1.0 | 134.573 | 18.575–21.280% | 15.978–23.436% |
| transfer2 | 86/86 | 1.0 | 114.298 | 18.575–21.280% | 15.978–23.436% |

The fully resampled panel and its repeat used [2922305526, 942087574, 4131194806, 2510077720] (three object roots, scanner). The regional transfer roots were [3433265367, 1388274706] (scanner, mechanical and contrast factors). The tighter design band is verified on the two designated scanner suites. The extra checks measure sensitivity beyond them. The fully resampled panel passed, but the design band did not generalize to every protocol statistic. In particular, its leakage tracking margin exceeded 28%. I retained the frozen scores and thresholds. The following lists every additional result outside 15–24%, excluding the identical population repeat.

* population, exchange, intrinsic_shape 14.818%
* population, exchange, volume_ratio 13.785%
* population, exchange, velocity 26.079%
* population, interleaving, volume_ratio 25.314%
* population, leakage, tracking 28.121%
* population, leakage, volume_ratio 24.942%
* population, leakage, velocity 26.930%
* population, dropout, volume_ratio 12.223%

## Reproduction and limits

Run `reproduce2.sh` from this directory for the tagged ARM64 build, archived positive replay, five controls, paired oracle suites, supplementary transfer checks, physical audits and source and result comparison. The script uses the saved test copies in the supplementary directories to preserve the original random roots. Check the copy against the task before reuse. The launcher sets two CPU slots, four thread flags, 4096 MiB and no network. It uses disposable containers and explicit cleanup on interruption. Only the requested temporary image tag is removed. The per-run sources, test hashes, cgroup counters, results and rewards are in runs/r2. The public inventory is in PUBLIC-HANDOFF.md. The private inventory is in runs/r2/task.sha256.

Runtimes are wall times on this shared ARM64 host. The operator derivatives hold support indices fixed, and the fit is an approximate inverse under noise and finite truncation. No agent success rate is inferred from these controls. Any replacement generator should independently recheck calibration because a change in the cohort can affect the protocol margins.
