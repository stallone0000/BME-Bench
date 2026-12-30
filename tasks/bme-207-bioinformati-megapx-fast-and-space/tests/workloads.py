#!/usr/bin/env python3
"""
Independent hidden workload generator for BME-Bench peptide screening engine.
Generates:
  - 12 scored proteomics batches spanning 6 distinct adversarial regimes (2 per regime)
    with realistic modular domain inclusion/loss, ragged lengths, mosaic cross-family
    domains, non-aligned bin counts, evolutionary drift, and adversarial de novo queries.
  - 6 exact-semantics & boundary edge-case batches.
All generation is 100% deterministic (fixed seeds) and strictly within CONTRACT.md.
"""
import os
import random

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {c: i for i, c in enumerate(AA)}

# Realistic proteome amino acid composition weights
AA_WEIGHTS = [
    8.25, 1.38, 5.46, 6.72, 3.86, 7.07, 2.27, 5.91, 5.80, 9.65,
    2.41, 4.06, 4.74, 3.93, 5.53, 6.65, 5.36, 6.86, 1.10, 2.92,
]

def load_losses(scores_path):
    with open(scores_path, "r", encoding="utf-8") as f:
        lines = [l.strip().split() for l in f if l.strip()]
    cols = lines[0]
    mat = {}
    for row in lines[1:]:
        for c, v in zip(cols, row[1:]):
            mat[(row[0], c)] = int(v)
    return [sorted([(mat[(a, a)] - mat[(a, b)], AA_IDX[b]) for b in AA]) for a in AA]

def rseq(rng, n, weighted=True):
    if weighted:
        return "".join(rng.choices(AA, weights=AA_WEIGHTS, k=n))
    return "".join(rng.choices(AA, k=n))

def mut(rng, seq, rate, losses, cons=True, il_bias=0.0):
    if rate <= 0.0 and il_bias <= 0.0:
        return seq
    out = list(seq)
    for i in range(len(out)):
        if il_bias > 0.0 and out[i] in ("I", "L") and rng.random() < il_bias:
            out[i] = "L" if out[i] == "I" else "I"
            continue
        if rng.random() < rate:
            if cons:
                cands = [AA[d] for dl, d in losses[AA_IDX[out[i]]] if 1 <= dl <= 3]
                out[i] = rng.choice(cands) if cands else rng.choice(AA)
            else:
                out[i] = rng.choice(AA)
    return "".join(out)

def trunc(rng, seq, max_frac=0.08):
    if len(seq) < 25 or max_frac <= 0.0:
        return seq
    cut_l = int(len(seq) * rng.uniform(0.0, max_frac * 0.5))
    cut_r = int(len(seq) * rng.uniform(0.0, max_frac * 0.5))
    res = seq[cut_l: len(seq) - cut_r if cut_r > 0 else len(seq)]
    return res if len(res) >= 10 else seq

def make_modular_family(
    rng,
    fsize,
    n_domains,
    dom_len_range,
    priv_len_range,
    losses,
    mut_rate=0.0008,
    trunc_frac=0.04,
    il_bias=0.0,
    extra_domains=None,
    short_noise=False,
    member_skew=False,
    n_core=2,
):
    """
    Build a related protein family of `fsize` collections organized into 3 sub-lineages
    (clades A, B, C) with conserved family domains undergoing lineage-level presence/absence
    and independent per-domain strain loss/attrition.
    This produces cohesive families (~65% pairwise containment) with many distinct exact
    support masks that cleanly retile over the 3 sub-lineages + core + singletons.
    """
    doms = [
        rseq(rng, int(rng.randint(*dom_len_range) * (1.15 if (d == n_core or d == n_core + 1) else 1.0)))
        for d in range(n_domains)
    ]
    presence = [[False] * n_domains for _ in range(fsize)]

    # Partition members into 2 primary sister clades A and B (binary phylogenetic split)
    half = fsize // 2
    clade_a = list(range(0, half))
    clade_b = list(range(half, fsize))

    for d in range(n_domains):
        if d < n_core:
            # Conserved ancestral core domain present in all members (A U B)
            for m in range(fsize):
                presence[m][d] = True
        elif d == n_core:
            # Clade-A specific domain
            for m in clade_a:
                presence[m][d] = True
        elif d == n_core + 1:
            # Clade-B specific domain
            for m in clade_b:
                presence[m][d] = True
        else:
            # Ancestral or clade-expanded domains carrying full clade A (or B) plus
            # 1-2 distinct strains from the sister clade (distinct pair per domain).
            # Every domain creates a distinct high-weight exact support mask (trapping
            # exact-support baselines), while subset-DP retiling reuses {core, A, B}
            # with zero extra shared lanes!
            idx = d - (n_core + 2)
            if idx % 2 == 0:
                for m in clade_a:
                    presence[m][d] = True
                k = idx // 2
                presence[clade_b[k % len(clade_b)]][d] = True
                if len(clade_b) >= 4 and k % 2 == 0:
                    presence[clade_b[(k + 1 + (k // 2)) % len(clade_b)]][d] = True
            else:
                for m in clade_b:
                    presence[m][d] = True
                k = idx // 2
                presence[clade_a[k % len(clade_a)]][d] = True
                if len(clade_a) >= 4 and k % 2 == 0:
                    presence[clade_a[(k + 1 + (k // 2)) % len(clade_a)]][d] = True

    collections = []
    for m in range(fsize):
        parts = []
        for d in range(n_domains):
            if presence[m][d]:
                seq = doms[d]
                if trunc_frac > 0.0 and rng.random() < 0.35:
                    seq = trunc(rng, seq, trunc_frac)
                seq = mut(rng, seq, mut_rate, losses, cons=True, il_bias=il_bias)
                parts.append(seq)
        if extra_domains is not None and extra_domains[m]:
            for ed in extra_domains[m]:
                parts.append(mut(rng, ed, mut_rate * 0.6, losses, cons=True, il_bias=il_bias))
        p_lo, p_hi = priv_len_range
        plen = rng.randint(p_lo, p_hi)
        if member_skew:
            if m == 0:
                plen = int(plen * 1.55)
            elif m == fsize - 1:
                plen = max(12, int(plen * 0.55))
        parts.append(rseq(rng, max(10, plen)))
        if short_noise:
            for _ in range(rng.randint(1, 3)):
                parts.insert(rng.randint(0, len(parts)), rseq(rng, rng.randint(1, 4)))
        collections.append("*".join(parts))
    return collections

def make_queries(rng, collections, Q, losses, bg_frac=0.45, unc_frac=0.25, min_bg_len=10, il_swap_prob=0.5):
    queries = []
    valid_prots = []
    for col in collections:
        ps = [p for p in col.split("*") if len(p) >= 12]
        if ps:
            valid_prots.append(ps)
    for _ in range(Q):
        r = rng.random()
        D = rng.randint(75, 100)
        if r < bg_frac:
            plen = rng.randint(min_bg_len, 30)
            seq = rseq(rng, plen)
        elif r < bg_frac + unc_frac:
            ps = rng.choice(valid_prots)
            p = rng.choice(ps)
            plen = min(len(p), rng.randint(7, 26))
            st = rng.randint(0, len(p) - plen)
            sub = list(p[st:st + plen])
            n_sub = rng.randint(1, min(3, plen))
            for idx in rng.sample(range(plen), n_sub):
                if sub[idx] == "I" and rng.random() < il_swap_prob:
                    sub[idx] = "L"
                elif sub[idx] == "L" and rng.random() < il_swap_prob:
                    sub[idx] = "I"
                elif rng.random() < 0.6:
                    cands = [AA[d] for dl, d in losses[AA_IDX[sub[idx]]] if 1 <= dl <= 4]
                    if cands:
                        sub[idx] = rng.choice(cands)
                else:
                    sub[idx] = rng.choice(AA)
            seq = "".join(sub)
        else:
            ps = rng.choice(valid_prots)
            p = rng.choice(ps)
            plen = min(len(p), rng.randint(5, 26))
            st = rng.randint(0, len(p) - plen)
            seq = p[st:st + plen]
            if rng.random() < 0.30:
                seq = mut(rng, seq, 1.0 / len(seq), losses, cons=True)
        queries.append((D, seq))
    return queries

def write_batch(path, B, L, collections, queries):
    assert 1 <= B <= 512
    assert 1 <= len(queries) <= 2400
    assert L in (4, 5)
    assert len(collections) == B
    tot_chars = 0
    for c in collections:
        assert 5 <= len(c) <= 24000
        tot_chars += len(c)
        assert any(len(p) >= 5 for p in c.split("*"))
    assert tot_chars <= 1500000
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{B} {len(queries)} {L}\n")
        for c in collections:
            f.write(c + "\n")
        for D, q in queries:
            assert 75 <= D <= 100
            assert 5 <= len(q) <= 32
            f.write(f"{D} {q}\n")

def partition_sizes(B, choices, rng):
    sizes = []
    rem = B
    while rem > 0:
        if rem <= max(choices) and rem >= min(choices):
            sizes.append(rem)
            break
        valid = [c for c in choices if rem - c == 0 or rem - c >= min(choices)]
        c = rng.choice(valid) if valid else min(rem, choices[0])
        sizes.append(c)
        rem -= c
    assert sum(sizes) == B
    return sizes

# --- 6 Scored Proteomics Regimes (2 batches each = 12 batches) ---

def gen_clade_hierarchy(seed, B, L, scale, losses):
    """Regime 1: Cohesive modular protein families (sizes 9-11) with overlapping domain subsets."""
    rng = random.Random(seed)
    prots = []
    for fsz in partition_sizes(B, [9, 10, 11], rng):
        prots.extend(make_modular_family(
            rng, fsz, n_domains=13, n_core=3,
            dom_len_range=(int(65 * scale), int(92 * scale)),
            priv_len_range=(int(24 * scale), int(44 * scale)),
            losses=losses, mut_rate=0.0005, trunc_frac=0.02, short_noise=True,
        ))
    rng.shuffle(prots)
    Q = 1100 if B <= 256 else 1400
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.30)
    return prots, queries

def gen_ragged_skew(seed, B, L, scale, losses):
    """Regime 2: Heavy-tailed ragged family & member lengths + terminal truncation + <5-aa fragments."""
    rng = random.Random(seed)
    prots = []
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    weights = [1.55, 1.35, 1.25] + [rng.uniform(0.65, 1.15) for _ in range(max(0, n_fam - 3))]
    mw = sum(weights) / len(weights)
    weights = [w / mw for w in weights]
    for fsz, w in zip(fsizes, weights):
        prots.extend(make_modular_family(
            rng, fsz, n_domains=13, n_core=3,
            dom_len_range=(int(62 * scale * w), int(88 * scale * w)),
            priv_len_range=(int(22 * scale * w), int(42 * scale * w)),
            losses=losses, mut_rate=0.0005, trunc_frac=0.05,
            short_noise=True, member_skew=True,
        ))
    rng.shuffle(prots)
    Q = 1200
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.28)
    return prots, queries

def gen_mosaic_cross_clade(seed, B, L, scale, losses):
    """Regime 3: Modular primary families + horizontal mobile domain cassettes shared across families."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    n_h = max(4, n_fam // 4)
    h_doms = [rseq(rng, int(105 * scale)) for _ in range(n_h)]
    prots = []
    for fidx, fsz in enumerate(fsizes):
        extras = [[] for _ in range(fsz)]
        h1 = fidx % n_h
        h2 = (fidx + 1) % n_h
        for m in range(fsz):
            if m < (fsz * 2) // 3:
                extras[m].append(h_doms[h1])
            if m >= fsz // 3:
                extras[m].append(h_doms[h2])
        prots.extend(make_modular_family(
            rng, fsz, n_domains=12, n_core=3,
            dom_len_range=(int(62 * scale), int(88 * scale)),
            priv_len_range=(int(22 * scale), int(42 * scale)),
            losses=losses, mut_rate=0.0005, trunc_frac=0.02,
            extra_domains=extras,
        ))
    rng.shuffle(prots)
    Q = 1200
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.28)
    return prots, queries

def gen_non_aligned_drift(seed, B, L, scale, losses):
    """Regime 4: Non-multiple-of-64 B, uneven family sizes (8..11), higher I/L & substitution drift."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [8, 9, 10, 11], rng)
    prots = []
    for fsz in fsizes:
        prots.extend(make_modular_family(
            rng, fsz, n_domains=13, n_core=3,
            dom_len_range=(int(65 * scale), int(92 * scale)),
            priv_len_range=(int(22 * scale), int(40 * scale)),
            losses=losses, mut_rate=0.0008, trunc_frac=0.03, il_bias=0.006,
        ))
    rng.shuffle(prots)
    Q = 1200
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.32, il_swap_prob=0.80)
    return prots, queries

def gen_adversarial_query_snr(seed, B, L, scale, losses):
    """Regime 5: Heavy decoy/background & near-miss chimeric query mix with repeated motifs."""
    prots, _ = gen_clade_hierarchy(seed, B, L, scale, losses)
    rng = random.Random(seed + 909)
    Q = 1700 if B <= 256 else 1900
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.48, unc_frac=0.25, min_bg_len=14, il_swap_prob=0.75)
    for i in range(0, min(60, Q), 3):
        queries[i] = queries[(i + 1) % Q]
    return prots, queries

def gen_large_scale(seed, B, L, scale, losses):
    """Regime 6: Large-scale metaproteome (B=448/512, Q=1800..2100) with skew + horizontal modules."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    n_h = max(6, n_fam // 4)
    h_doms = [rseq(rng, int(105 * scale)) for _ in range(n_h)]
    prots = []
    for fidx, fsz in enumerate(fsizes):
        w = 1.40 if fidx < 4 else (0.75 if fidx >= n_fam - 5 else 1.0)
        extras = [[] for _ in range(fsz)]
        h1 = fidx % n_h
        for m in range(fsz):
            if m < (fsz * 2) // 3:
                extras[m].append(h_doms[h1])
        prots.extend(make_modular_family(
            rng, fsz, n_domains=12, n_core=3,
            dom_len_range=(int(62 * scale * w), int(88 * scale * w)),
            priv_len_range=(int(22 * scale * w), int(42 * scale * w)),
            losses=losses, mut_rate=0.0005, trunc_frac=0.03,
            extra_domains=extras, short_noise=(fidx % 3 == 0),
        ))
    rng.shuffle(prots)
    Q = 1800 if B == 448 else 2100
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.40, unc_frac=0.28)
    return prots, queries

SCORED_SPECS = [
    ("R1a_clade_L4",   "clade_hierarchy",          gen_clade_hierarchy,       4101, 256, 4, 1.00),
    ("R1b_clade_L5",   "clade_hierarchy",          gen_clade_hierarchy,       4102, 384, 5, 0.72),
    ("R2a_skew_L4",    "ragged_length_skew",       gen_ragged_skew,           4201, 256, 4, 1.00),
    ("R2b_skew_L5",    "ragged_length_skew",       gen_ragged_skew,           4202, 320, 5, 0.72),
    ("R3a_mosaic_L4",  "mosaic_cross_clade",       gen_mosaic_cross_clade,    4301, 320, 4, 0.95),
    ("R3b_mosaic_L5",  "mosaic_cross_clade",       gen_mosaic_cross_clade,    4302, 256, 5, 0.76),
    ("R4a_drift_L4",   "non_aligned_drift",        gen_non_aligned_drift,     4401, 224, 4, 1.00),
    ("R4b_drift_L5",   "non_aligned_drift",        gen_non_aligned_drift,     4402, 300, 5, 0.72),
    ("R5a_advq_L4",    "adversarial_query_snr",    gen_adversarial_query_snr, 4501, 384, 4, 0.88),
    ("R5b_advq_L5",    "adversarial_query_snr",    gen_adversarial_query_snr, 4502, 256, 5, 0.76),
    ("R6a_scale_L4",   "large_scale_metaproteome", gen_large_scale,           4601, 448, 4, 0.88),
    ("R6b_scale_L5",   "large_scale_metaproteome", gen_large_scale,           4602, 512, 5, 0.62),
]

# --- Family 7: Exact Semantics & Boundary Edge Cases (6 cases) ---

def generate_edge_batches(out_dir):
    edge_meta = []

    p1 = os.path.join(out_dir, "E1_minimal_keys_IL.in")
    write_batch(
        p1, 1, 4,
        ["A*CD*EFG*AAAA*AAAAA*YYYYY*IIIII*WWWWW"],
        [
            (100, "AAAAA"),
            (100, "YYYYY"),
            (100, "IIIII"),
            (100, "LLLLL"),
            (100, "IILII"),
            (100, "ILLII"),
            (100, "ILLLI"),
            (100, "ACDEF"),
        ],
    )
    edge_meta.append(("E1_minimal_keys_IL", p1))

    p2 = os.path.join(out_dir, "E2_threshold_integer_exact.in")
    write_batch(
        p2, 2, 4,
        [
            "ACDEFGHIKLMNPQRSTVWY*WWWWW",
            "YYYYYWWWWWCCCCCPPPPP",
        ],
        [
            (85, "ACDEFGHIKLW"),
            (86, "ACDEFGHIKLW"),
            (100, "ACDEFGH"),
            (75, "ACDEFWW"),
            (75, "ACDEFGWW"),
            (76, "ACDEFGWW"),
            (75, "ACDEFGHIKLMNPQRSTVWYWWWWWWWWWWWW"),
            (99, "YYYYYWWWWWCCCCCPPPPPYYYYYWWWWWCC"),
            (100, "YYYYYWWWWWCCCCCPPPPP"),
        ],
    )
    edge_meta.append(("E2_threshold_integer_exact", p2))

    p3 = os.path.join(out_dir, "E3_repeats_overlaps.in")
    write_batch(
        p3, 3, 5,
        [
            "AAAAAAAAAA*MPEPTIDEKMPEPTIDEK",
            "AAAAAAAAA*WWWWW",
            "CCCCCCCCCC*YYYYYYYYYY",
        ],
        [
            (100, "AAAAAAAAAA"),
            (100, "AAAAAAAAAA"),
            (80,  "AAAAACAAAA"),
            (75,  "MPEPTIDEKMPEPTIDEK"),
            (100, "WWWWW"),
            (100, "WWWWWWWW"),
        ],
    )
    edge_meta.append(("E3_repeats_overlaps", p3))

    p4 = os.path.join(out_dir, "E4_blosum_boundary_L5.in")
    write_batch(
        p4, 4, 5,
        [
            "WCHPY*ASVIL",
            "RNDCQ*EGKMF",
            "PTVWY*HIKLM",
            "WCHPY*RNDCQ*PTVWY",
        ],
        [
            (100, "SSVIL"),
            (100, "STVIL"),
            (100, "ASVLL"),
            (100, "ASLLL"),
            (100, "ATLLL"),
            (100, "WCHPY"),
            (100, "WCHPF"),
            (100, "WCHPW"),
            (100, "WCHPA"),
            (75,  "WCHPYASVIL"),
        ],
    )
    edge_meta.append(("E4_blosum_boundary_L5", p4))

    p5 = os.path.join(out_dir, "E5_star_short_exclusion.in")
    write_batch(
        p5, 4, 4,
        [
            "A*CD*EFG*HIKL*MNPQR",
            "MNPQR*A*CD*EFG*HIKL",
            "ACDE*FGHI*KLMN*PQRST",
            "PQRST*KLMN*FGHI*ACDE",
        ],
        [
            (100, "MNPQR"),
            (100, "PQRST"),
            (100, "ACDEF"),
            (100, "EFGHI"),
            (100, "HIKLM"),
            (100, "KLMNP"),
            (75,  "MNPQRPQRST"),
        ],
    )
    edge_meta.append(("E5_star_short_exclusion", p5))

    p6 = os.path.join(out_dir, "E6_multi_bin_calls.in")
    rng = random.Random(2999)
    shared = rseq(rng, 40)
    cols6 = [shared + "*" + rseq(rng, 30) for _ in range(16)]
    qs6 = [
        (100, shared[:12]),
        (85, shared[5:25]),
        (75, shared[10:30]),
    ] + [(rng.randint(75, 100), rseq(rng, rng.randint(6, 24))) for _ in range(25)]
    write_batch(p6, 16, 4, cols6, qs6)
    edge_meta.append(("E6_multi_bin_calls", p6))

    return edge_meta

def generate_scored_batches(out_dir, scores_path):
    losses = load_losses(scores_path)
    meta = []
    for name, family, fn, seed, B, L, scale in SCORED_SPECS:
        prots, queries = fn(seed, B, L, scale, losses)
        path = os.path.join(out_dir, f"{name}.in")
        write_batch(path, B, L, prots, queries)
        meta.append({
            "name": name,
            "family": family,
            "path": path,
            "B": B,
            "Q": len(queries),
            "L": L,
        })
    return meta

if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1]
    scores_path = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    e = generate_edge_batches(out_dir)
    s = generate_scored_batches(out_dir, scores_path)
    print(f"Generated {len(e)} edge batches and {len(s)} scored batches in {out_dir}")
