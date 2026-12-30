# Preserve a nanopore depth audit through three archive cutbacks

A sequencing lab retains whole resampling trajectories for reproducibility review. Its storage allocation falls twice after the initial export. A discarded trajectory cannot be recovered. Reviewers compare the uninterrupted depth series with what they would have seen if they had stopped at the first repeated call. Both analyses must remain representative at every capacity. The full read bin provides a reproducibility reference without establishing the original molecular sequence.

Extend the count encoder in `/workspace/features.py` and the haploid decoder in `/workspace/labels.py`. Return strand-aware calls, exact diagnostics and one ordered archive per window. The required interface, read coverage rules and joint error limits are in `/workspace/CONTRACT.md`.

Work offline in `/workspace`. Leave the implementation ready for import under `python3`. You may add helper modules and prebuild local CPU kernels. The small `python3 smoke.py` check covers interface shapes only.
