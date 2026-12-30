# Private prospective test of sensitivity to partial lineage sharing.
# Keep lineage size 8, use 3-6 carriers and preserve stricter regime ranges.
for cfg in REGIMES:
    cfg["carrier_counts"] = [k for k in cfg["carrier_counts"] if k <= 6]
    assert min(cfg["carrier_counts"]) >= 3
