# Commit spatial molecule calls during a long-read run

Two aliquots of the same spatially barcoded cDNA library were sequenced separately. One provides fragment counts. The other delivers mapped long reads in successive batches. Coverage differs between aliquots, and some long reads have lost most of their spatial tag.

Implement the two hooks in `/workspace/caller.py` and `/workspace/umi_filtering.py`. Assign each reported read to its spot and original molecule within its gene. The pipeline commits each batch before releasing the next. Later copies can extend a family, but published calls are final. The downstream splice analysis keeps just one mapped representative per family.

Read `/workspace/CONTRACT.md` for the data, interfaces, constraints and scoring. Run `python3 smoke.py` from `/workspace` for a minimal interface check. Leave your modules there ready for offline CPU inference.
