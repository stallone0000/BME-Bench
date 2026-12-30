A pooled single-cell RNA study must track anonymous donors across four successive targeted captures. Each readout droplet contributes to two complementary libraries. Partial barcodes identify groups of droplets, but the correspondence within each group is lost. Different cells can dominate the two libraries from the same doublet.

Complete `/workspace/cluster.py` and `/workspace/consensus.py`. Initialize the compiled discovery engine, assign droplet reliabilities and select profile locks. Report diploid dosages and normalized donor and donor-pair probabilities for each incoming panel. The instrument selects the next overlap from the reported dosages, retains singlet-weighted evidence there and discards the raw reads.

Read `/workspace/CONTRACT.md` for the assay, interfaces, transfer rule and scoring. Keep the supplied adapter and engine intact. Work offline and deterministically on CPU. Run `python3 smoke.py` in `/workspace` for a minimal interface check.
