"""Exact CONTRACT.md metrics and validation."""
from collections import defaultdict

VALID_BASES = set("ACGT")
VALID_UMI_TAIL = set("ACG")

AXES = ("spatial","identity","family","phantom","lost_rep")
LIMITS = {
    'wash': dict(zip(AXES, (0.05046, 0.08301, 0.08329, 0.22353, 0.10617))),
    'burst': dict(zip(AXES, (0.08036, 0.12468, 0.13567, 0.34844, 0.14933))),
    'dropout': dict(zip(AXES, (0.06633, 0.12059, 0.12134, 0.34519, 0.15293))),
    'crowd': dict(zip(AXES, (0.063, 0.11035, 0.11701, 0.29861, 0.13407))),
    'short': dict(zip(AXES, (0.06789, 0.11492, 0.12123, 0.3304, 0.14105))),
    'reload': dict(zip(AXES, (0.07217, 0.11228, 0.12504, 0.30998, 0.13675))),
    'pooled': dict(zip(AXES, (0.06661, 0.11103, 0.11726, 0.30936, 0.13628))),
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


def aggregate_regimes(regime_means):
    return {k:sum(row[k] for row in regime_means)/len(regime_means) for k in AXES}


def merge(wl, waves, calls):
    """Validate local decisions, union by gene and key, then reduce local winners."""
    families = defaultdict(list)
    winners = defaultdict(list)
    blocks = []
    offset = 0
    for wave, out in zip(waves, calls, strict=True):
        blocks.extend(r[1] for r in wave)
        seen = set()
        keys = set()
        if type(out) is not list:
            raise ValueError("expected family list")
        for rep, (tag,u), ids in out:
            if type(tag) is not str or tag not in wl or not is_valid_umi(u):
                raise ValueError("invalid key")
            if type(ids) is not list or not ids or any(type(i) is not int or
                    not offset <= i < len(blocks) for i in ids):
                raise ValueError("membership outside current epoch")
            if ids != sorted(set(ids)) or seen.intersection(ids):
                raise ValueError("duplicate or unordered read")
            seen.update(ids)
            genes = {wave[i-offset][0] for i in ids}
            if len(genes) != 1 or type(rep) is not int or rep != choose_rep(blocks, ids):
                raise ValueError("gene or local rank mismatch")
            k = genes.pop(),tag,u
            if k in keys:
                raise ValueError("duplicate local family")
            keys.add(k)
            families[k].extend(ids)
            winners[k].append(rep)
        offset += len(wave)
    return [(choose_rep(blocks, winners[k]), k[1:], ids) for k,ids in families.items()]
