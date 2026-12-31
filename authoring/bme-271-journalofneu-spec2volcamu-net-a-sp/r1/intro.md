# Role A hardening report · Round 1

## Reconstruction task

The same two estimation hooks still run in separate persistent processes. The grader uses trusted copies of the fixed feature, spatial and volume operators. The starter and instrument are byte-identical to the archive. The previous winner therefore enters through the same interface and sees all the observations allowed by the new contract.

The paired run and both query runs now have separately sampled fractional cap displacement, six spectral peak displacements and new coherent scalp and spectral patterns. Contact losses, heteroscedastic noise, broadband drift and transient contamination coexist. One subject-wide decomposition no longer describes the observations. BOLD reconstruction also depends on a shared, trial-varying vascular gain driven by all six regions. The network history and sensitivity are unknown. Each local response then sends a subject-specific fraction to one of two adjacent territories, preserving the sum of the signed drives. The clean generator checks this equality before imaging. Only estimates and their stated bounds are required from solvers.

The 108 graded subjects span retuning, overlapping intermittent emissions, contact faults, directed drainage with overlapping anatomy, adaptation with corrupt calibration and compound stress. Each regime balances 18 combinations of history length and sensitivity band. Only calibration images are supplied. The two query runs supply no BOLD labels. The benchmark is offline within a subject and uses an enforced 2304 MiB sum of peak RSS over the verifier and both method processes. There is no online causality claim.

## Grounding and checks

The pinned upstream revision is `ce9222c374a5a78f0818eb7c09e8c3799d4f11b7`. See `PROVENANCE.md` for the paper and file mapping, scope and redistribution caveat. The compact encoder retains the upstream multiscale branches, fusion and temporal attention. The decoder retains the four spatial traversals, scan and realignment. The synthetic remount and vascular laws are benchmark extensions. They do not claim clinical validity or reproduce trained model performance.

In Docker, `r1/check.sh` executed the original forward code with matched parameters and the compact scan backend. Maximum differences for the encoder and spatial scan were both zero. Branch, attention and recurrent contributions were nonzero. A second implementation checked all five metrics on one extra subject per regime, including explicit padded 27-voxel windows, a sorted-percentile calculation and a separately reconstructed volume. Agreement held at relative tolerance 1e−12. All ten contract limits matched the executable limits. The solved public shape check passed. See `r1-runs/linkage.log`.

The public tree contains one synthetic shape smoke. The manifest passed Harbor 0.28.0 schema validation. The task text and paths passed the identity and provenance audit. `PUBLIC-HANDOFF.md` contains public hashes only. The full private manifest is `r1/locked.sha256`. The previous B report was read before editing. Earlier B and C reports describe the prior task.

## Calibration and holdout

An early local fatigue model gave the multivariate baseline insufficient separation from the oracle. The shared network model makes gain errors propagate across territories. A low-gain pilot subject had no coefficients above 0.5. Active now measures errors on the strongest absolute query decile per subject, keeping low-gain subjects represented. Quiet measures predicted activity near rest. Structure uses root mean SSIM dissimilarity. Source measures signed trace recovery, while Volume measures relative tissue error. Thus temporal smoothing, spatial spillover, amplitude shrinkage and quiet suppression carry different costs.

The oracle profiles common cap motion and regional tuning per run, estimates interference with missing data and uses uncertainty-weighted smoothing. It jointly refines robust hemodynamic fits, shared history-dependent gain and directed drainage from the paired observations. It reads no hidden data, labels, seeds or regime identifiers. Its parameter grid approximates the continuous phantom.

Development used seed 169451823 and a separate tuning panel 4232265182 for the final design. The ten thresholds and all task files were locked before drawing validation seed 3518163603. The copy in `r1/validation/` differs only in the default graded seed. Interface probes are unchanged. No holdout adjustment was needed. Each panel ran twice in clean containers. All regime and pooled values matched exactly across repeats. The results below use 100 × (1 − error / limit) on the pooled mean and the largest regime mean separately for each metric. Easier individual regimes can have more slack. The reported maxima are the binding regime checks.

