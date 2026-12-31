from collections import Counter
import pandas as pd
from evidence import (labels, POSITIVE_RELATIONS, NEGATIVE_RELATIONS, NEUTRAL_RELATIONS, NO_RELATIONS, _aggregate_relation_within_doc)
def aggregate_relations(df):
    """Aggregate relations at document level and compute edge metrics."""
    group_cols = ["e1_str_norm", "e2_str_norm", "PMCID"]

    # Step 1: filter out Unrelated
    df = df[df["processed_relation"] != "Unrelated"].copy()

    # Doc-level: hierarchical voting per (e1, e2, PMCID)
    doc_level = []
    for (e1, e2, pmcid), group in df.groupby(group_cols):
        dominant = _aggregate_relation_within_doc(group["processed_relation"])
        doc_level.append({
            "e1_str_norm": e1,
            "e2_str_norm": e2,
            "PMCID": pmcid,
            "doc_relation": dominant,
        })

    doc_df = pd.DataFrame(doc_level)

    combo_rows = []
    for (e1, e2), group in doc_df.groupby(["e1_str_norm", "e2_str_norm"]):
        rels = group["doc_relation"]
        pos = int(rels.isin(POSITIVE_RELATIONS).sum())
        neg = int(rels.isin(NEGATIVE_RELATIONS).sum())
        neutral = int(rels.isin(NEUTRAL_RELATIONS).sum())
        no_assoc = int(rels.isin(NO_RELATIONS).sum())

        yes_total = pos + neg + neutral
        total = yes_total + no_assoc
        yes_ratio = yes_total / total if total > 0 else 0
        direction = (pos - neg) / yes_total if yes_total > 0 else 0

        rel_counter = Counter(rels)

        combo_rows.append({
            "e1_str_norm": e1,
            "e2_str_norm": e2,
            "doc_count": len(group),
            "yes_count": yes_total,
            "total_count": total,
            "pos_count": pos,
            "neg_count": neg,
            "neutral_count": neutral,
            "no_association_count": no_assoc,
            "as_score": round(yes_ratio, 4),
            "ee_score": round(direction, 4),
            **{rel: rel_counter.get(rel, 0) for rel in labels},
            "pmcids": ",".join(map(str, group["PMCID"].unique())),
        })

    return doc_df, pd.DataFrame(combo_rows)
