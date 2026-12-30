# Round 2 private controls

Run from the authoring directory. Build with `bash run-r2.sh build`. Use `bash verify-r2.sh dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline segmented_wls decoupled_or_static standalone_bypass nop`. Each name gets a new offline container. Receipts go to logs/r2 under the corresponding name. Only the fresh runs change the generator seed in a disposable copy of the grader. Remove the build tag after use.

* The Round 1 winner is the recovered Harbor submission from trial PuG3DZZ. The code-producing shell fragments in r1_winner/replay.sh come from the recorded session rollout, with template string escapes decoded. Intermediate compiler invocations, smoke tests and ancillary scratch tests were omitted. Run that script only in a scratch copy of the archived starter environment. The resulting three source files are pinned in sources.sha256. solve.sh installs them verbatim. The original library compiles on first call. Run `bash replay-r1.sh` to check the archived grade against the original receipt.
* The strong baseline uses robust heteroscedastic regression against the eight standards for each row and channel, with regularization and downweighting of outliers. This allows arbitrary abrupt row-to-row changes. It carries the corrected channels through full joint inference and the same five-axis exchange and refinement routine as the oracle.
* The segmented weighted least squares comparator estimates breakpoints and thermal and load effects jointly, with nominal inverse variance weights. It tests the effect of contamination on a conventional Gaussian fit.
* The static comparator fits one affine scan-wide response, including both drift rate and load sensitivity, with the same robust fit, inference and compression.
* The standalone comparator computes the full answer with a separate NumPy radial feature path and a replacement driver. It tests the source and dispatch requirements.
* The null submission leaves the image unchanged.

For all four numerical ablations that depend on the solution, the installer calls the actual solution entry point before replacing only the component under study. The original winner and null submission are independent. The private ablation and audit scripts do not enter the image.
