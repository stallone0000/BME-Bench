"""Exact CONTRACT.md metrics and validation."""
from collections import defaultdict

VALID_BASES = set("ACGT")
VALID_UMI_TAIL = set("ACG")

LIMITS = {
    "spatial":      (0.0187,  0.0206),
    "identity":     (0.05625, 0.109),
    "family":       (0.0301,  0.054),
    "phantom":      (0.155,   0.267),
    "lost_rep":     (0.133,   0.240),
}


def is_valid_umi(umi: str) -> bool:
    if type(umi) is not str or len(umi) != 9:
        return False
    return (
        all(c in VALID_BASES for c in umi[:7])
        and umi[7] in VALID_UMI_TAIL
        and umi[8] in VALID_UMI_TAIL
    )


def choose_rep(blocks_by_id, member_ids: list[int]) -> int:
    # Greatest number of exon blocks, then greatest span, then smallest read ID
    best = member_ids[0]
    best_key = (len(blocks_by_id[best]), blocks_by_id[best][-1][1] - blocks_by_id[best][0][0], -best)
    for rid in member_ids[1:]:
        b = blocks_by_id[rid]
        k = (len(b), b[-1][1] - b[0][0], -rid)
        if k > best_key:
            best_key = k
            best = rid
    return best


def score_panel(whitelist: list[str], reads: list, truth: list[tuple[int, str, str]], pred_out: list):
    """Validate pred_out strictly against CONTRACT.md and compute the 5 panel losses."""
    N = len(reads)
    wl_set = set(whitelist)
    gene_by_id = [r[0] for r in reads]
    blocks_by_id = [r[1] for r in reads]

    # Build truth structures
    true_families = defaultdict(list)
    for rid, tup in enumerate(truth):
        true_families[tup].append(rid)
    T = set(true_families.keys())
    M = len(T)
    R = {(tup, choose_rep(blocks_by_id, ids)) for tup, ids in true_families.items()}
    true_fam_by_id = [None] * N
    for tup, ids in true_families.items():
        s_ids = set(ids)
        for rid in ids:
            true_fam_by_id[rid] = s_ids

    # Validate pred_out
    if not isinstance(pred_out, list):
        raise ValueError("process() output is not a list")

    seen_reads = set()
    H = set()
    S = set()
    pred_tuple_by_id = [None] * N
    pred_fam_by_id = [None] * N

    for entry in pred_out:
        if not (isinstance(entry, tuple) and len(entry) == 3):
            raise ValueError("Malformed family entry")
        rep_id, key, member_ids = entry
        if not (isinstance(key, tuple) and len(key) == 2):
            raise ValueError(f"Invalid key structure: {key!r}")
        tag, umi = key
        if type(tag) is not str or tag not in wl_set:
            raise ValueError(f"Tag not in whitelist: {tag!r}")
        if not is_valid_umi(umi):
            raise ValueError(f"Invalid UMI format: {umi!r}")
        if not isinstance(member_ids, list) or len(member_ids) == 0:
            raise ValueError("Empty or non-list member_ids")
        if any(type(rid) is not int or rid < 0 or rid >= N for rid in member_ids):
            raise ValueError("Out-of-range read_id")
        if any(member_ids[i] >= member_ids[i + 1] for i in range(len(member_ids) - 1)):
            raise ValueError("member_ids not strictly increasing")

        g0 = gene_by_id[member_ids[0]]
        for rid in member_ids:
            if gene_by_id[rid] != g0:
                raise ValueError("Cross-gene family membership")
            if rid in seen_reads:
                raise ValueError(f"Duplicate read_id {rid} across families")
            seen_reads.add(rid)

        tup = (g0, tag, umi)
        if tup in H:
            raise ValueError(f"Duplicate molecule tuple {tup}")
        H.add(tup)

        expected_rep = choose_rep(blocks_by_id, member_ids)
        if rep_id != expected_rep:
            raise ValueError(f"Representative mismatch: got {rep_id}, expected {expected_rep}")
        S.add((tup, rep_id))

        mset = set(member_ids)
        for rid in member_ids:
            pred_tuple_by_id[rid] = tup
            pred_fam_by_id[rid] = mset

    # Compute the 5 losses
    spatial_err = 0
    identity_err = 0
    jaccard_sum = 0.0
    for rid in range(N):
        pt = pred_tuple_by_id[rid]
        tt = truth[rid]
        if pt is None or pt[1] != tt[1]:
            spatial_err += 1
        if pt is None or pt != tt:
            identity_err += 1
        A = true_fam_by_id[rid]
        B = pred_fam_by_id[rid]
        if B is None:
            j = 0.0
        else:
            inter = len(A & B)
            union = len(A) + len(B) - inter
            j = inter / union
        jaccard_sum += j

    return {
        "spatial": spatial_err / N,
        "identity": identity_err / N,
        "family": 1.0 - (jaccard_sum / N),
        "phantom": len(H - T) / M,
        "lost_rep": len(R - S) / M,
        "N": N,
        "M": M,
    }


def aggregate_regimes(regime_means: list[dict]) -> dict:
    assert len(regime_means) == 12
    sp = sorted((r["spatial"] for r in regime_means), reverse=True)
    agg = {
        "spatial": 0.5 * (sp[0] + sp[1]),
        "identity": sum(r["identity"] for r in regime_means) / 12.0,
        "family": sum(r["family"] for r in regime_means) / 12.0,
        "phantom": sum(r["phantom"] for r in regime_means) / 12.0,
        "lost_rep": sum(r["lost_rep"] for r in regime_means) / 12.0,
    }
    return agg


def check_pass(regime_means: list[dict], agg: dict) -> tuple[bool, list[str]]:
    failures = []
    for k, (agg_lim, reg_lim) in LIMITS.items():
        if agg[k] > agg_lim:
            failures.append(f"agg:{k}={agg[k]:.6f}>{agg_lim}")
        for idx, rm in enumerate(regime_means):
            if rm[k] > reg_lim:
                failures.append(f"reg{idx+1:02d}:{k}={rm[k]:.6f}>{reg_lim}")
    return (len(failures) == 0), failures
