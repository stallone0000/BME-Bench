# Compress a nanopore read-depth audit

A sequencing lab can keep only a small fraction of its resampled read panels for downstream review. Each retained panel must represent the same reads as depth increases. A good selection preserves how often the sequence changes, how its length drifts, and how much uncertainty remains. Agreement with the full read bin measures reproducibility. It does not establish the sequence of the original molecule.

Extend the count encoder in `/workspace/features.py` and the haploid decoder in `/workspace/labels.py`. Produce strand-aware calls, exact diagnostic traces and a fixed-size, unweighted selection per aligned window. All four error limits and the worst-regime limits in `/workspace/CONTRACT.md` apply together.

Work offline in `/workspace`. You can add helper modules and compile local CPU kernels. Leave the implementation ready for import under `python3`. Use `python3 smoke.py` for a small interface check. It does not assess numerical accuracy or selection quality.
