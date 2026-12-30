# Protect spatial splice calls during a long-read run

A spatially barcoded library was split between short- and long-read sequencing. You have fragment counts and mapped fragment starts from the first aliquot. The other arrives in four batches. Some long reads carry a real spatial tag and UMI attached to a different molecule's insert. Reporting one can replace the genuine representative used in downstream splice analysis.

Implement both hooks in `/workspace/caller.py` and `/workspace/umi_filtering.py`. Recover the spatial molecule families of genuine reads and omit recombinants. The pipeline commits each batch before releasing the next. Later copies can extend a family, but published calls are final.

Read `/workspace/CONTRACT.md` for observations, interfaces, constraints and scoring. Run `python3 smoke.py` from `/workspace` for a minimal interface check. Leave your modules there ready for offline CPU inference.
