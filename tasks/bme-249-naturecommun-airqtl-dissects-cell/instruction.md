# Reconcile paired single-cell libraries and resolve cis effects

A sequencing core profiled two cell states from the same donors. An audit uncovered sample-sheet errors. State labels and genotypes are reliable, but whole expression libraries may carry the wrong donor labels in either state. The core needs donor-aligned expression summaries and signed joint effects for individual variants before selecting regulatory links for follow-up.

Complete the extensions in `/workspace/kinship.py` and `/workspace/heritability.py`. The first supplies adjusted expression in genotype order, nuisance covariates and a covariance model for repeated observations. The second receives only projected association statistics. Recover shared effects, state-restricted effects and reversals while controlling false associations and false state differences.

Read `/workspace/CONTRACT.md` for the scientific targets, interfaces and evaluation. Run `cd /workspace && python3 smoke.py` for a small shape check. The starter raises until both functions are implemented. Work offline on CPU and leave the protected kernels and driver intact.
