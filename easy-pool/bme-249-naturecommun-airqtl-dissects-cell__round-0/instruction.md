# Resolve paired-state cis effects

A sequencing core has profiled two cell states from the same donors. Many cells share a genotype, nearby variants can track each other, and technical variation can look like a change in regulation. The core needs signed effects for individual variants in both states before it selects candidate regulatory links for follow-up.

Complete the two extension points in `/workspace/kinship.py` and `/workspace/heritability.py`. The first supplies adjusted expression summaries and a covariance model for repeated observations. The second estimates joint effects from the engine's projected association statistics. Recover shared effects, state-restricted effects and reversals while keeping spurious associations and spurious state differences small.

Read `/workspace/CONTRACT.md` for the data model, fixed interfaces and numerical gates. Run `cd /workspace && python3 smoke.py` to exercise both interfaces on a small shape check. The starter raises until you implement both functions. Your submission runs offline on CPU. Leave the protected kernels and driver intact.
