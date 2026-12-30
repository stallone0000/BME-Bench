A pooled single-cell RNA study must track the same anonymous donors through four successive targeted captures. Each panel shares only half its loci with its predecessor. The instrument retains singlet-weighted evidence on that overlap and discards the raw reads. A confident error can lose a donor several panels later.

Complete `/workspace/cluster.py` and `/workspace/consensus.py`. Initialize the compiled discovery engine, assign droplet reliabilities and select profile locks. Report diploid dosages and normalized donor and donor-pair probabilities as each panel arrives. Doublets may combine different cell states with opposing allelic expression.

Read `/workspace/CONTRACT.md` for the assay, interfaces, transfer rule and scoring. Keep the supplied adapter and engine intact. Work offline and deterministically on CPU. Run `python3 smoke.py` in `/workspace` for a minimal interface check.
