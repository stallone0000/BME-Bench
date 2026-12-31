from evidence import labels

def postprocess_relations(df):
    """Pass through relation labels (no keyword heuristic applied)."""
    df["processed_relation"] = df["r0"].clip(lower=0)
    return df
