from collections import Counter
import pandas as pd
labels = [
    "association",
    "increaseAssociation",
    "decreaseAssociation",
    "positiveCorrelation",
    "negativeCorrelation",
    "consists",
    "causalEffect",
    "substitution",
    "NoAssociation",
    "Unrelated",
]
POSITIVE_RELATIONS = ["increaseAssociation", "positiveCorrelation", "consists"]
NEGATIVE_RELATIONS = ["decreaseAssociation", "negativeCorrelation", "substitution"]
NEUTRAL_RELATIONS = ["causalEffect", "association"]
NO_RELATIONS = ["NoAssociation", "Unrelated"]
def _normalize_aids_str(x):
    """Normalize annotation_id string: strip whitespace, join with comma."""
    if pd.isna(x):
        return pd.NA
    toks = [t.strip() for t in str(x).split(",") if t.strip()]
    if not toks:
        return pd.NA
    return ",".join(toks)


def _get_aid_to_rep(cdf):
    """Cluster annotation IDs within one ID namespace by greedy bridge-merge (frequency-ordered).

    Returns:
        aid_to_rep_aid_str: dict mapping each individual aid → representative aid string
        rep_aids_str_to_all_aid_set: dict mapping representative → set of all member aids
    """
    merged_cnt = Counter()
    aid_to_rep_aid_str = {}
    rep_aids_str_to_all_aid_set = {}

    for col in ["e1_annotation_id", "e2_annotation_id"]:
        merged_cnt.update(cdf[col].dropna().astype(str))

    def ensure_rep(rep):
        if rep not in rep_aids_str_to_all_aid_set:
            rep_aids_str_to_all_aid_set[rep] = set()

    def merge_reps(rep_keep, rep_drop):
        if rep_keep == rep_drop:
            return
        ensure_rep(rep_keep)
        moved = rep_aids_str_to_all_aid_set.pop(rep_drop, set())
        rep_aids_str_to_all_aid_set[rep_keep].update(moved)
        for a in moved:
            aid_to_rep_aid_str[a] = rep_keep

    for aids_str, cnt in merged_cnt.most_common():
        aids = [a.strip() for a in aids_str.split(",") if a.strip()]
        if not aids:
            continue

        existing_reps = {aid_to_rep_aid_str[a] for a in aids if a in aid_to_rep_aid_str}
        if len(existing_reps) >= 2:
            reps_sorted = sorted(existing_reps, key=lambda r: (-merged_cnt.get(r, 0), r))
            rep_keep = reps_sorted[0]
            for rep_drop in reps_sorted[1:]:
                merge_reps(rep_keep, rep_drop)
            existing_reps = {rep_keep}

        if len(existing_reps) == 1:
            rep = next(iter(existing_reps))
        else:
            rep = aids_str

        ensure_rep(rep)
        rep_aids_str_to_all_aid_set[rep].update(aids)
        for a in aids:
            aid_to_rep_aid_str[a] = rep

    return aid_to_rep_aid_str, rep_aids_str_to_all_aid_set


def _add_rep_aid_cols(cdf, aid_to_rep_aid_str, rep_aids_str_to_all_aid_set):
    """Add representative annotation_id columns to the DataFrame."""
    cdf = cdf.copy()

    e1_norm = cdf["e1_annotation_id"].map(_normalize_aids_str)
    e2_norm = cdf["e2_annotation_id"].map(_normalize_aids_str)

    def to_rep(normed_aids_str):
        if pd.isna(normed_aids_str):
            return pd.NA
        for t in str(normed_aids_str).split(","):
            t = t.strip()
            if not t:
                continue
            rep = aid_to_rep_aid_str.get(t)
            if rep is not None:
                return rep
        return normed_aids_str

    e1_rep = e1_norm.map(to_rep)
    e2_rep = e2_norm.map(to_rep)

    e1_rep_all = e1_rep.map(rep_aids_str_to_all_aid_set).combine_first(e1_rep)
    e2_rep_all = e2_rep.map(rep_aids_str_to_all_aid_set).combine_first(e2_rep)

    cdf["e1_rep_aid"] = e1_rep
    cdf["e2_rep_aid"] = e2_rep
    cdf["e1_rep_aid_to_all"] = e1_rep_all
    cdf["e2_rep_aid_to_all"] = e2_rep_all

    return cdf

def _aggregate_relation_within_doc(
    relation_results,
    no_assoc_label="NoAssociation",
    tie_prefer="association",
    ratio_2x=2.0,
):
    """Aggregate multiple sentence-level relation labels for ONE (doc, e1, e2) pair.

    Hierarchical voting:
    1) Remove Unrelated (already filtered before calling)
    2) NoAssociation vs any association → majority wins
    3) Among associations: correlation vs association vs consist/substitution → highest group
    4) Within group: directional resolution with 2x threshold
    """
    labels = [str(x).strip() for x in relation_results]
    cnt = Counter(labels)

    corr_pos = cnt.get("positiveCorrelation", 0)
    corr_neg = cnt.get("negativeCorrelation", 0)
    corr_total = corr_pos + corr_neg

    assoc_neutral = cnt.get("association", 0)
    assoc_inc = cnt.get("increaseAssociation", 0)
    assoc_dec = cnt.get("decreaseAssociation", 0)
    causal = cnt.get("causalEffect", 0)
    assoc_total = assoc_neutral + assoc_inc + assoc_dec + causal

    consist = cnt.get("consists", 0)
    substitution = cnt.get("substitution", 0)
    consist_sub_total = consist + substitution

    any_assoc_total = corr_total + assoc_total + consist_sub_total

    # Step 2: NoAssociation vs any association
    no_cnt = cnt.get(no_assoc_label, 0)
    if no_cnt > any_assoc_total:
        return no_assoc_label
    if any_assoc_total == 0:
        return no_assoc_label

    # Step 3: pick winning group (tie-break: correlation > association > consist/sub)
    group_scores = {
        "correlation": corr_total,
        "association": assoc_total,
        "consist_or_substitution": consist_sub_total,
    }
    winning_group = max(
        group_scores,
        key=lambda g: (group_scores[g], {"correlation": 3, "association": 2, "consist_or_substitution": 1}[g]),
    )

    # Step 4: correlation resolution
    if winning_group == "correlation":
        if corr_pos and not corr_neg:
            return "positiveCorrelation"
        if corr_neg and not corr_pos:
            return "negativeCorrelation"
        if corr_pos >= ratio_2x * corr_neg:
            return "positiveCorrelation"
        if corr_neg >= ratio_2x * corr_pos:
            return "negativeCorrelation"
        return tie_prefer

    # Step 5: association resolution
    if winning_group == "association":
        if causal and causal >= max(1, assoc_neutral + assoc_inc + assoc_dec):
            return "causalEffect"
        if assoc_inc and not assoc_dec:
            return "increaseAssociation"
        if assoc_dec and not assoc_inc:
            return "decreaseAssociation"
        if assoc_inc and assoc_dec:
            if assoc_inc >= ratio_2x * assoc_dec:
                return "increaseAssociation"
            if assoc_dec >= ratio_2x * assoc_inc:
                return "decreaseAssociation"
            return "association"
        return "association"

    # Step 6: consist/substitution resolution
    if consist >= substitution:
        return "consists"
    return "substitution"


def normalize(df):
    """Corpus IDs are already namespaced, so bridges have corpus scope."""
    frame = _add_rep_aid_cols(df, *_get_aid_to_rep(df))
    a, b = frame.e1_rep_aid, frame.e2_rep_aid
    frame['e1_str_norm'] = a.where(a < b, b)
    frame['e2_str_norm'] = b.where(a < b, a)
    frame['edge'] = frame.groupby(['e1_str_norm','e2_str_norm']).ngroup()
    frame['block'] = frame.groupby(['edge','PMCID']).ngroup()
    return frame
