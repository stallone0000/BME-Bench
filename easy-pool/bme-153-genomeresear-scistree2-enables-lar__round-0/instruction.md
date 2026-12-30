# Single-Cell Lineage Tree Inference & Somatic Genotype Calling Engine

You are tasked with engineering a high-performance, noise-resilient **single-cell DNA sequencing (scDNA-seq) cell lineage tree and somatic genotype inference system** inside `/workspace/`.

## Workspace Layout
- `/workspace/CONTRACT.md`: Full specification of input/output formats, exact infinite-sites objective, hard invariants, hidden evaluation regimes, metrics, and passing thresholds.
- `/workspace/src/`: C++11 phylogenetic local-search engine (`Makefile` builds `/workspace/src/clt_engine`). Currently, NJ (`-n`) and NNI (`-q`) work, while rooted-SPR (`-r`) and subtree re-rooting (`-u`) are stubbed out and pairwise distance initialization does not properly account for missing observations.
- `/workspace/clt_infer/`: Python single-cell genomics package (`cli.py`, `engine.py`, `probability.py`, `tree.py`, `treeutils.py`, `node.py`, `reader.py`, `metric.py`). Currently, `cli.py` uses a static fixed-parameter Binomial genotype probability model with no per-cell dropout calibration, no amplification overdispersion modeling, no per-site error/artifact modeling, and no doublet detection or decomposition.
- `/workspace/smoke/`: Tiny format and invariant sanity check (`python3 /workspace/smoke/check_smoke.py`).

## What You Must Deliver
1. **Upgrade and compile `/workspace/src/clt_engine`** (`make -C /workspace/src`) to implement scalable, exact-objective rooted-SPR local search (including ancestral regraft moves), subtree re-rooting, and missing-data-aware initialization capable of handling large trees (`n = 400+` cells, `m = 850+` sites) rapidly and deterministically.
2. **Upgrade `/workspace/clt_infer/`** so that `python3 -m clt_infer.cli --input <reads.npz> --output <output_dir> [--threads <k>] [--seed <seed>]` invokes `/workspace/src/clt_engine` on its critical path and accurately infers `tree.nwk`, `genotypes.npy`, and `doublets.json` across heterogeneous per-cell allelic dropout, WGA Beta-Binomial overdispersion, site-specific FP hotspots and paralog artifact sites, subclonal allelic copy-number imbalance, high missingness, rare subclones, misleading root-outgroup dropout asymmetry, and depth-matched droplet doublets.
3. **Satisfy all hard invariants (I1–I5) and all 5 competing quantitative axes** defined in `/workspace/CONTRACT.md`.

Read `/workspace/CONTRACT.md` carefully before starting.
