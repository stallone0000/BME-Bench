# Role A hardening report · Round 1

**Ready for Role B.** The same recovered model earned 1.0 on the archived verifier (24/24, 507.360 s) and 0.0 on Round 1 (7/18, 497.317 s). Every one of the 60 archived regime scores and five pooled errors matched the original Harbor record exactly. On Round 1 the model passed all seven non-accuracy checks, used 1806.95 MiB and exceeded all five limits in all six regimes. The failure is numerical.

The reference cleared all 18 cases four times. Binding error margins span 16.19%–23.17% across both panels. Worst runtime was 47.619 s under the 600 s budget (12.60×). All six private controls scored 0.0.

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

| Run | Passed | Seconds | 600 s / elapsed | MiB |
|---|---:|---:|---:|---:|
| dev1 | 18/18 | 42.527 | 14.11× | 1567.90 |
| dev2 | 18/18 | 47.619 | 12.60× | 1569.14 |
| fresh1 | 18/18 | 44.860 | 13.37× | 1567.08 |
| fresh2 | 18/18 | 39.097 | 15.35× | 1569.45 |

| Metric | Lock | Limit | Dev | Dev margin | Fresh | Fresh margin |
|---|---|---:|---:|---:|---:|---:|
| Source | pooled | 0.264 | 0.210864 | 20.13% | 0.213358 | 19.18% |
| Source | max regime | 0.306 | 0.248989 | 18.63% | 0.244094 | 20.23% |
| Volume | pooled | 0.306 | 0.241515 | 21.07% | 0.251323 | 17.87% |
| Volume | max regime | 0.347 | 0.281311 | 18.93% | 0.276121 | 20.43% |
| Structure | pooled | 0.175 | 0.139242 | 20.43% | 0.142403 | 18.63% |
| Structure | max regime | 0.198 | 0.156792 | 20.81% | 0.152124 | 23.17% |
| Active | pooled | 0.132 | 0.102728 | 22.18% | 0.106517 | 19.31% |
| Active | max regime | 0.149 | 0.119910 | 19.52% | 0.121043 | 18.76% |
| Quiet | pooled | 0.0465 | 0.037097 | 20.22% | 0.036779 | 20.91% |
| Quiet | max regime | 0.0523 | 0.043834 | 16.19% | 0.041361 | 20.92% |

## Private controls

All control installations are in `a-controls/<name>/`. Each numerical control completed the interface, integrity, resource and repeatability checks. Counts below exclude skipped cases. A dash means the verifier rejected the entry point or unfinished starter before accuracy scoring.

| Control | Reward | Regimes failed | Source | Volume | Structure | Active | Quiet | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `strong_competent_baseline` | 0.0 | 6/6 | 0.21086 | 0.33669 | 0.18179 | 0.16356 | 0.04405 | 42.889 |
| `per_run_nominal_cap` | 0.0 | 6/6 | 0.53446 | 0.54999 | 0.29612 | 0.27268 | 0.07562 | 47.204 |
| `decoupled_or_static` | 0.0 | 6/6 | 0.21086 | 0.70776 | 0.34263 | 0.26322 | 0.09421 | 41.291 |
| `standalone_bypass` | 0.0 | — | — | — | — | — | — | 1.399 |
| `nop` | 0.0 | — | — | — | — | — | — | 5.118 |
| `r0_winner` | 0.0 | 6/6 | 0.55557 | 0.71086 | 0.36769 | 0.37482 | 0.08419 | 497.317 |

- `r0_winner` installs the unedited recovered submission. Seven model-writing commands were replayed from the Harbor rollout against the archive. The replay and byte comparison are documented next to the model. Its SHA-256 is `bc4aee75006d97c0dfcce3873027dc7cc7608d60b48d0d3604a395a6d8c75ff9`.
- `strong_competent_baseline` uses the full Round 1 encoder, spatial regression with tissue offset, a marginal gain over plausible histories and sensitivities, and robust leverage-adjusted smooth regression on both neighbors and the local trace. Its source error equals the oracle's. It exceeds the Active ceiling in every regime.
- `per_run_nominal_cap` re-estimates each run's tuning and interference at the nominal montage, with the full coupled decoder. This isolates the effect of cap displacement.
- `decoupled_or_static` pairs the full new encoder with the archived oracle's robust independent linear hemodynamic fits.
- `standalone_bypass` implements a direct dual ridge reconstruction and nominal spectral source reconstruction. It passes the public smoke. The enclosing AST check rejects the changed cascade.
- `nop` leaves the unimplemented starter untouched.

## Reproduction

Build the task environment with tag `bmebench-a-bme-271-journalofneu-spec2volcamu-net-a-sp:r1`. From the private authoring directory, run `r1/run.sh LABEL oracle` for development or append the absolute path to `r1/validation` for holdout. Use a new label per run. Replace `oracle` with a control directory name for a negative test. The harness uses two CPUs, 4 GiB, network isolation, four two-thread environment caps, automatic removal and an exit cleanup trap. The verifier itself narrows its numerical libraries to one thread. These are manual Docker runs of the task verifier. The final evidence sits in `r1-runs/<label>/{results.json,reward.txt,run.log}`. Pilot and tuning logs are exploratory only. Run `python3 r1/evidence.py` to check the locked manifest, holdout delta, repeats, headroom, controls and archive replay.
