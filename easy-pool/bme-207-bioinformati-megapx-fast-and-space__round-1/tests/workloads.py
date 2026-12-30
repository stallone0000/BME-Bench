#!/usr/bin/env python3
"""
Independent hidden workload generator for BME-Bench live peptide publication engine.
Generates:
  - 6 scored five-epoch streams spanning 6 distinct adversarial regimes (fresh seeds,
    independent per-source family groupings, cross-source overlaps with both static
    source 0 and sister dynamic feed, consecutive & alternating source revisions,
    ragged lengths, mosaic mobile domains, non-aligned bin counts, evolutionary drift,
    and adversarial decoy/retired-version queries).
  - 10 exact-semantics, boundary, and multi-epoch lifecycle edge-case streams.
All generation is 100% deterministic (fixed seeds) and strictly within CONTRACT.md.
"""
import os
import random

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA)
AA_IDX = {c: i for i, c in enumerate(AA)}


def validate_token(tok, allow_empty=True):
    if allow_empty and tok == "-":
        return
    assert tok and tok != "-", f"invalid empty token: {tok!r}"
    parts = tok.split("*")
    for p in parts:
        assert len(p) >= 1, f"empty '*'-delimited segment in token: {tok!r}"
        assert all(ch in AA_SET for ch in p), f"non-alphabet residue in token: {tok!r}"


def validate_query(D, q):
    assert 75 <= D <= 100, f"invalid D={D}"
    assert 5 <= len(q) <= 32, f"invalid query length {len(q)}"
    assert all(ch in AA_SET for ch in q), f"non-alphabet residue in query: {q!r}"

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
    mut_rate=0.0005,
    trunc_frac=0.03,
    il_bias=0.0,
    extra_domains=None,
    short_noise=False,
    member_skew=False,
    n_core=3,
):
    """
    Build a related protein family of `fsize` collections organized into sister
    clades A and B with conserved core domains, clade-specific domains, and
    cross-clade ancestral/expanded domains creating rich overlapping support masks.
    """
    doms = [
        rseq(rng, int(rng.randint(*dom_len_range) * (1.15 if (d == n_core or d == n_core + 1) else 1.0)))
        for d in range(n_domains)
    ]
    presence = [[False] * n_domains for _ in range(fsize)]

    half = fsize // 2
    clade_a = list(range(0, half))
    clade_b = list(range(half, fsize))

    for d in range(n_domains):
        if d < n_core:
            for m in range(fsize):
                presence[m][d] = True
        elif d == n_core:
            for m in clade_a:
                presence[m][d] = True
        elif d == n_core + 1:
            for m in clade_b:
                presence[m][d] = True
        else:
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

def make_queries(rng, collections, Q, losses, bg_frac=0.40, unc_frac=0.28, min_bg_len=10, il_swap_prob=0.5):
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
        validate_token(c, allow_empty=False)
        assert 5 <= len(c) <= 24000
        tot_chars += len(c)
        assert any(len(p) >= 5 for p in c.split("*"))
    assert tot_chars <= 1500000
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{B} {len(queries)} {L}\n")
        for c in collections:
            f.write(c + "\n")
        for D, q in queries:
            validate_query(D, q)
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

# --- 6 Independent Scored Proteomics Regimes ---

def gen_clade_hierarchy(seed, B, L, scale, losses):
    """Regime 1: Cohesive modular protein families (sizes 9-11) with overlapping domain subsets."""
    rng = random.Random(seed)
    prots = []
    for fsz in partition_sizes(B, [9, 10, 11], rng):
        prots.extend(make_modular_family(
            rng, fsz, n_domains=13, n_core=3,
            dom_len_range=(int(64 * scale), int(90 * scale)),
            priv_len_range=(int(24 * scale), int(42 * scale)),
            losses=losses, mut_rate=0.0005, trunc_frac=0.02, short_noise=True,
        ))
    rng.shuffle(prots)
    Q = 1350
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.30)
    return prots, queries

def gen_ragged_skew(seed, B, L, scale, losses):
    """Regime 2: Heavy-tailed ragged family & member lengths + terminal truncation + <5-aa fragments."""
    rng = random.Random(seed)
    prots = []
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    weights = [1.60, 1.42, 1.24] + [rng.uniform(0.68, 1.14) for _ in range(max(0, n_fam - 3))]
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
    Q = 1250
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.28)
    return prots, queries

def gen_mosaic_cross_clade(seed, B, L, scale, losses):
    """Regime 3: Modular primary families + horizontal mobile domain cassettes shared across families."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    n_h = max(4, n_fam // 4)
    h_doms = [rseq(rng, int(102 * scale)) for _ in range(n_h)]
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
    Q = 1250
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.28)
    return prots, queries

def gen_non_aligned_drift(seed, B, L, scale, losses):
    """Regime 4: Prime non-multiple-of-64 B=379, uneven family sizes (9..11), higher I/L & substitution drift."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [9, 10, 11], rng)
    prots = []
    for fsz in fsizes:
        prots.extend(make_modular_family(
            rng, fsz, n_domains=13, n_core=3,
            dom_len_range=(int(64 * scale), int(90 * scale)),
            priv_len_range=(int(22 * scale), int(40 * scale)),
            losses=losses, mut_rate=0.0006, trunc_frac=0.03, il_bias=0.006,
        ))
    rng.shuffle(prots)
    Q = 1200
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.38, unc_frac=0.32, il_swap_prob=0.82)
    return prots, queries

def gen_adversarial_query_snr(seed, B, L, scale, losses):
    """Regime 5: Heavy decoy/background & near-miss chimeric query mix with repeated motifs."""
    prots, _ = gen_clade_hierarchy(seed, B, L, scale, losses)
    rng = random.Random(seed + 1319)
    Q = 1850
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.52, unc_frac=0.24, min_bg_len=14, il_swap_prob=0.75)
    for i in range(0, min(72, Q), 3):
        queries[i] = queries[(i + 1) % Q]
    return prots, queries

def gen_large_scale(seed, B, L, scale, losses):
    """Regime 6: Large-scale metaproteome (B=512, Q=2050) with skew + horizontal modules."""
    rng = random.Random(seed)
    fsizes = partition_sizes(B, [10, 11], rng)
    n_fam = len(fsizes)
    n_h = max(6, n_fam // 4)
    h_doms = [rseq(rng, int(102 * scale)) for _ in range(n_h)]
    prots = []
    for fidx, fsz in enumerate(fsizes):
        w = 1.38 if fidx < 4 else (0.76 if fidx >= n_fam - 5 else 1.0)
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
    Q = 2050
    queries = make_queries(rng, prots, Q, losses, bg_frac=0.40, unc_frac=0.28)
    return prots, queries

# 6 independent five-epoch traces with distinct refresh patterns and bin geometries
SCORED_SPECS = [
    ("clade_hierarchy", gen_clade_hierarchy, 384, 4, 0.98, (2, 1, 2, 1)),
    ("ragged_length_skew", gen_ragged_skew, 384, 5, 0.74, (1, 2, 2, 1)),
    ("mosaic_cross_clade", gen_mosaic_cross_clade, 384, 4, 0.95, (1, 2, 1, 2)),
    ("non_aligned_drift", gen_non_aligned_drift, 379, 5, 0.75, (2, 2, 1, 2)),
    ("adversarial_query_snr", gen_adversarial_query_snr, 384, 5, 0.74, (2, 1, 1, 2)),
    ("large_scale_metaproteome", gen_large_scale, 512, 4, 0.86, (1, 1, 2, 1)),
]

# --- Family 7: Exact Semantics, Boundary, & Multi-Epoch Lifecycle Edge Cases (10 streams) ---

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
            (80, "AAAAACAAAA"),
            (75, "MPEPTIDEKMPEPTIDEK"),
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
            (75, "WCHPYASVIL"),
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
            (75, "MNPQRPQRST"),
        ],
    )
    edge_meta.append(("E5_star_short_exclusion", p5))

    p6 = os.path.join(out_dir, "E6_multi_bin_calls.in")
    rng = random.Random(5101)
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

def epoch(out_dir, name, banks, loss, refresh, queries, steps):
    B = len(banks[0])
    assert len(banks) == 3 and all(len(bank) == B for bank in banks)
    for tok in banks[0]:
        validate_token(tok, allow_empty=False)
        assert any(len(p) >= 5 for p in tok.split("*")), f"source 0 lacks >=5-aa protein: {tok!r}"
    for s in (1, 2):
        for tok in banks[s]:
            validate_token(tok, allow_empty=True)
    active = ["*".join(s for s in col if s != "-") for col in zip(*banks)]
    path = os.path.join(out_dir, name + ".in")
    write_batch(path, B, loss, active, queries)
    if not refresh:
        header = [f"{B} {steps} {loss}"] + sum(banks, [])
    else:
        header = [str(refresh)] + banks[refresh]
    tail = [str(len(queries))] + [f"{d} {seq}" for d, seq in queries]
    return path, ("\n".join(header) + "\n").encode(), ("\n".join(tail) + "\n").encode()

def edge_streams(out_dir):
    for name, path in generate_edge_batches(out_dir):
        with open(path) as f:
            B, Q, L = map(int, f.readline().split())
            base = [f.readline().strip() for _ in range(B)]
            queries = [(int(d), x) for d, x in (f.readline().split() for _ in range(Q))]
        yield name, [epoch(out_dir, name, [base, ["-"] * B, ["-"] * B], L, 0, queries, 1)]

    # E7: Duplicate accession across sources, partial withdrawal, full expiry, and re-entry
    banks = [["AAAAA", "YYYYY"], ["MPEPTIDEK", "-"], ["MPEPTIDEK", "AAAAA"]]
    queries = [(100, x) for x in ("AAAAA", "YYYYY", "MPEPTIDEK", "VEALK")]
    steps = []
    for e, r in enumerate([0, 1, 2, 2, 1]):
        if r:
            banks[r] = ["-", "VEALK"] if e in (1, 2) else ["MPEPTIDEK", "-"]
        steps.append(epoch(out_dir, f"E7_expiry_{e}", [list(b) for b in banks], 5, r, queries, 5))
    yield "E7_duplicate_expiry_and_reentry", steps

    # E8: Cross-64 bitset boundary (B=65), consecutive same-source refresh (1,1,2,2), empty & <5-aa tokens
    rng8 = random.Random(88421)
    B8 = 65
    motif_s0 = rseq(rng8, 16)
    motif_s1 = rseq(rng8, 16)
    motif_s2 = rseq(rng8, 16)
    b8_0 = [motif_s0 + "*" + rseq(rng8, 12) for _ in range(B8)]
    b8_1 = [motif_s1 if b % 3 == 0 else ("-" if b % 3 == 1 else "A*CD*EFGH") for b in range(B8)]
    b8_2 = [motif_s1 + "*" + motif_s2 if b % 2 == 0 else motif_s0 for b in range(B8)]
    banks8 = [b8_0, b8_1, b8_2]
    steps8 = []
    for e, r in enumerate([0, 1, 1, 2, 2]):
        if r == 1:
            if e == 1:
                banks8[1] = ["-" for _ in range(B8)]
            else:
                banks8[1] = [motif_s2 if b in (0, 63, 64) else "-" for b in range(B8)]
        elif r == 2:
            if e == 3:
                banks8[2] = [rseq(rng8, 10) if b >= 60 else "-" for b in range(B8)]
            else:
                banks8[2] = [motif_s1 if b in (0, 31, 32, 63, 64) else "AC*DF" for b in range(B8)]
        q8 = [
            (100, motif_s0[:10]),
            (90, motif_s1[:10]),
            (85, motif_s2[:10]),
            (75, rseq(rng8, 20)),
        ]
        steps8.append(epoch(out_dir, f"E8_cross64_{e}", [list(b) for b in banks8], 4, r, q8, 5))
    yield "E8_cross64_consecutive_refresh", steps8

    # E9: Max B=512 envelope boundary with max-length 32-aa peptide & D=75/100
    rng9 = random.Random(99103)
    B9 = 512
    shared9 = rseq(rng9, 32)
    b9_0 = [(shared9 if b in (0, 63, 64, 255, 511) else rseq(rng9, 10)) for b in range(B9)]
    b9_1 = ["-" if b % 4 else shared9[:16] for b in range(B9)]
    b9_2 = ["-" for _ in range(B9)]
    banks9 = [b9_0, b9_1, b9_2]
    steps9 = []
    for e, r in enumerate([0, 1]):
        if r == 1:
            banks9[1] = [shared9 if b == 511 else "-" for b in range(B9)]
        q9 = [
            (100, shared9),
            (75, shared9[:16] + "WWWWWWWWWWWWWWWW"),
            (100, "YYYYY"),
        ]
        steps9.append(epoch(out_dir, f"E9_maxB_{e}", [list(b) for b in banks9], 5, r, q9, 2))
    yield "E9_maxB512_maxlen32_envelope", steps9

    # E10: Three-way Venn overlap (S0∩S1∩S2, S1∩S2\S0, S0∩S1, S0∩S2) under alternating withdrawal
    p_all = "ACDEFGHIKL"
    p_12 = "MNPQRSTVWY"
    p_01 = "WWWWWCCCCC"
    p_02 = "YYYYYHHHHH"
    p_1only = "DDDDDEEEEE"
    p_2only = "KKKKKRRRRR"
    B10 = 12
    banks10 = [
        [f"{p_all}*{p_01}*{p_02}" for _ in range(B10)],
        [f"{p_all}*{p_12}*{p_01}*{p_1only}" for _ in range(B10)],
        [f"{p_all}*{p_12}*{p_02}*{p_2only}" for _ in range(B10)],
    ]
    q10 = [(100, s) for s in (p_all, p_12, p_01, p_02, p_1only, p_2only)]
    steps10 = []
    for e, r in enumerate([0, 1, 2, 1, 2]):
        if e == 1:
            banks10[1] = ["-" for _ in range(B10)]
        elif e == 2:
            banks10[2] = [p_2only for _ in range(B10)]
        elif e == 3:
            banks10[1] = [f"{p_12}*{p_1only}" for _ in range(B10)]
        elif e == 4:
            banks10[2] = [f"{p_all}*{p_12}*{p_02}" for _ in range(B10)]
        steps10.append(epoch(out_dir, f"E10_venn_{e}", [list(b) for b in banks10], 4, r, q10, 5))
    yield "E10_threeway_overlap_withdrawal", steps10

def generate_scored_batches(out_dir, scores_path, offset=0):
    losses = load_losses(scores_path)
    for idx, (name, generate, B, L, scale, order) in enumerate(SCORED_SPECS):
        seed = offset + 8491337 + idx * 199
        rng = random.Random(seed)
        base, initial = generate(seed, B, L, scale, losses)
        banks = [base, [], []]
        steps = []
        prev = initial
        for e, r in enumerate((0,) + order):
            for s in ([r] if r else [1, 2]):
                # Independent reshuffling of provisional collections with overlapping accessions
                # drawn from BOTH the retained release (source 0) and the sister dynamic feed.
                dyn_ratio = rng.uniform(0.415, 0.435)
                layer, _ = generate(seed + e * 29 + s * 7, B, L, scale * dyn_ratio, losses)
                overlap_bins = rng.sample(range(B), B // 6)
                for oi, b in enumerate(overlap_bins):
                    donor = (banks[3 - s] if (banks[3 - s] and oi % 3 != 0) else base)
                    cand_parts = [p for p in donor[b].split("*") if len(p) >= 5]
                    if cand_parts:
                        layer[b] += "*" + rng.choice(cand_parts)
                # Exercise empty dynamic contributions on non-aligned & skewed regimes
                if idx in (1, 3):
                    for eb in rng.sample(range(B), max(1, B // 64)):
                        layer[eb] = "-"
                banks[s] = layer
            merged = ["*".join(x for x in t if x != "-") for t in zip(*banks)]
            q = make_queries(
                rng, merged, len(initial), losses,
                bg_frac=0.55 if idx == 4 else 0.35,
                il_swap_prob=0.82 if idx == 3 else 0.45,
            )
            if idx == 4:
                q[::12] = initial[::12]
            if e:
                q[::7] = prev[::7]
            prev = q
            steps.append(epoch(out_dir, f"{name}_{e}", [list(b) for b in banks], L, r, q, len(order) + 1))
        yield name, steps
