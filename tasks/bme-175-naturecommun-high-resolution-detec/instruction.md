A single-cell sequencing pipeline needs an allele-specific copy number caller for diploid chromosome panels. Amplification can suppress a homolog across several bins and mimic a deletion. Some alterations affect only one cell, others recur in a lineage, and a loss of heterozygosity can leave total depth unchanged.

Complete the two missing stages in `/workspace/preprocessing.py` and `/workspace/postprocessing.py`. Work below the edit markers. The existing pipeline imports these modules, builds the allelic state space and publishes maximal runs. Preserve its interfaces. A separate executable will not be invoked.

Read `/workspace/CONTRACT.md` for measurement conventions, output constraints and all grading criteria. Your implementation must run deterministically offline on CPU. Use `cd /workspace && python3 smoke.py` for a tiny interface check. Accuracy is evaluated on unseen synthetic chromosomes. All five pooled limits and every regime limit must hold for credit.
