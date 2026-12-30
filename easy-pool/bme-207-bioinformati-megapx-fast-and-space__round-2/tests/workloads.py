#!/usr/bin/env python3
"""Deterministic synthetic proteomics workload generator for hidden verification.

Generates strictly CONTRACT.md-compliant multi-epoch streams across:
  - 3 edge/correctness/withdrawal streams
  - 2 determinism & zero-observation-leak streams (identical references, different queries)
  - 6 independent adversarial 5-epoch scored proteomics regimes
"""
import os
import random

AA = "ACDEFGHIKLMNPQRSTVWY"


def rand_protein(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(AA) for _ in range(length))


def mutate_protein(rng: random.Random, seq: str, n_mut: int) -> str:
    if n_mut <= 0 or not seq:
        return seq
    arr = list(seq)
    for _ in range(n_mut):
        pos = rng.randrange(len(arr))
        cur = arr[pos]
        nxt = AA[(AA.index(cur) + rng.randrange(1, 20)) % 20]
        arr[pos] = nxt
    return "".join(arr)


def join_tokens(prots):
    nonempty = [p for p in prots if p]
    if not nonempty:
        return "-"
    return "*".join(nonempty)


def validate_and_write_stream(path: str, B: int, T: int, L: int, cohort1, cohort2, epochs):
    assert 1 <= B <= 512, f"B out of range: {B}"
    assert 1 <= T <= 5, f"T out of range: {T}"
    assert L in (4, 5), f"L out of range: {L}"
    assert len(cohort1) == B and all(c in (0, 1) for c in cohort1)
    assert len(cohort2) == B and all(c in (0, 1) for c in cohort2)
    assert len(epochs) == T

    cur = [None, None, None]
    lines = [
        f"{B} {T} {L}",
        " ".join(str(x) for x in cohort1),
        " ".join(str(x) for x in cohort2),
    ]
    for e, ep in enumerate(epochs):
        if e == 0:
            blocks = ep["blocks"]
            assert len(blocks) == 3
            for s in range(3):
                assert len(blocks[s]) == B
                cur[s] = list(blocks[s])
                lines.append(" ".join(cur[s]))
        else:
            s = ep["refresh"]
            c = ep["revision"]
            assert s in (1, 2) and c in (0, 1)
            blk = ep["block"]
            assert len(blk) == B
            roster = cohort1 if s == 1 else cohort2
            for b in range(B):
                if roster[b] != c:
                    assert blk[b] == cur[s][b], f"epoch {e} bin {b} outside cohort changed!"
            cur[s] = list(blk)
            lines.append(f"{s} {c}")
            lines.append(" ".join(cur[s]))

        # Validate per-bin & total collection bounds
        tot_chars = 0
        for b in range(B):
            assert cur[0][b] != "-" and any(len(seg) >= 5 for seg in cur[0][b].split("*")), \
                f"epoch {e} bin {b}: source 0 lacks >=5 residue protein"
            parts = [cur[s][b] for s in range(3) if cur[s][b] != "-"]
            coll = "*".join(parts)
            assert 5 <= len(coll) <= 24000, f"epoch {e} bin {b}: len={len(coll)}"
            tot_chars += len(coll)
        assert tot_chars <= 1500000, f"epoch {e}: total chars {tot_chars} > 1500000"

        queries = ep["queries"]
        assert 1 <= len(queries) <= 2400, f"epoch {e}: Q={len(queries)}"
        lines.append(str(len(queries)))
        for D, pep in queries:
            assert 75 <= D <= 100, f"bad D={D}"
            assert 5 <= len(pep) <= 32 and "*" not in pep, f"bad peptide len={len(pep)}"
            lines.append(f"{D} {pep}")

    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


def sample_queries_from_bins(rng: random.Random, cur_sources, B: int, Q: int,
                             frac_match: float, frac_uncertain: float, frac_repeat: float):
    """Build a realistic query batch with matches, uncertain near-threshold, repeated, and background peptides."""
    # Extract eligible proteins per bin from current active sources
    bin_prots = [[] for _ in range(B)]
    for b in range(B):
        for s in range(3):
            tok = cur_sources[s][b]
            if tok != "-":
                for seg in tok.split("*"):
                    if len(seg) >= 10:
                        bin_prots[b].append(seg)

    queries = []
    n_match = int(Q * frac_match)
    n_uncert = int(Q * frac_uncertain)
    n_rep = int(Q * frac_repeat)
    n_bg = Q - n_match - n_uncert - n_rep

    # Exact / homologous matches
    match_pool = []
    for _ in range(n_match):
        b = rng.randrange(B)
        prots = bin_prots[b]
        seq = rng.choice(prots)
        plen = rng.randint(8, min(26, len(seq)))
        st = rng.randint(0, len(seq) - plen)
        pep = seq[st:st + plen]
        if rng.random() < 0.35:
            pep = mutate_protein(rng, pep, 1)
        D = rng.choice([75, 80, 85, 90, 95, 100])
        queries.append((D, pep))
        match_pool.append((D, pep))

    # Uncertain near-threshold peptides (chimeric / mutated around 75-90%)
    for _ in range(n_uncert):
        b = rng.randrange(B)
        seq = rng.choice(bin_prots[b])
        plen = rng.randint(9, min(24, len(seq)))
        st = rng.randint(0, len(seq) - plen)
        pep = seq[st:st + plen]
        # Replace tail 2-4 residues with random background so hit ratio hovers near D
        cut = rng.randint(max(5, plen - 5), plen - 1)
        pep = pep[:cut] + rand_protein(rng, plen - cut)
        D = rng.choice([75, 78, 80, 83, 85, 88, 90])
        queries.append((D, pep))

    # Repeated records
    for _ in range(n_rep):
        if match_pool and rng.random() < 0.7:
            queries.append(rng.choice(match_pool))
        else:
            pep = rand_protein(rng, rng.randint(10, 22))
            D = rng.choice([75, 80, 85, 90])
            queries.append((D, pep))
            match_pool.append((D, pep))

    # Pure background / decoy peptides
    for _ in range(n_bg):
        plen = rng.randint(10, 28)
        D = rng.choice([75, 80, 85, 90, 95, 100])
        queries.append((D, rand_protein(rng, plen)))

    rng.shuffle(queries)
    return queries


def generate_edge_streams(out_dir: str):
    paths = {}

    # 1. Edge min B=1, empty cohorts, short <5 proteins, L=4, boundary peptide lengths 5 and 32
    p1 = os.path.join(out_dir, "edge_min_b1_empty_cohorts.stream")
    c1 = [0]
    c2 = [1]
    e0_blocks = [["MPEPTIDEK*ACDE"], ["-"], ["VEALK*FG"]]
    epochs1 = [
        {"blocks": e0_blocks, "queries": [
            (75, "MPEPT"), (100, "MPEPTIDEK"), (85, "VEALK"), (100, "A" * 32), (75, "YYYYY")
        ]},
        # Revise empty cohort (1, 1) -> bin 0 has cohort1=0 so unchanged!
        {"refresh": 1, "revision": 1, "block": ["-"], "queries": [(80, "MPEPTIDEK"), (90, "VEALK")]},
        # Revise active cohort (1, 0) -> add protein overlapping source 2 + short junk
        {"refresh": 1, "revision": 0, "block": ["VEALK*ABC*GHPQRSTV"], "queries": [
            (100, "GHPQRSTV"), (75, "VEALK"), (85, "MPEPTIDEK")
        ]},
        # Revise active cohort (2, 1) -> withdraw VEALK from source 2 (still in source 1!)
        {"refresh": 2, "revision": 1, "block": ["AB*CD"], "queries": [
            (100, "VEALK"), (100, "GHPQRSTV"), (85, "QQQQQ")
        ]},
        # Revise active cohort (1, 0) -> withdraw VEALK from source 1 too (now completely gone!)
        {"refresh": 1, "revision": 0, "block": ["-"], "queries": [
            (75, "VEALK"), (75, "GHPQRSTV"), (100, "MPEPTIDEK")
        ]},
    ]
    validate_and_write_stream(p1, 1, 5, 4, c1, c2, epochs1)
    paths["edge_min_b1_empty_cohorts"] = p1

    # 2. Edge withdrawal, multi-source overlap, repeated revisions, leading-zero AAAAA & max YYYYY, L=5
    p2 = os.path.join(out_dir, "edge_withdrawal_and_overlap.stream")
    rng = random.Random(20702)
    B = 16
    c1 = [b % 2 for b in range(B)]
    c2 = [(b // 2) % 2 for b in range(B)]
    ov01 = "WWWWWACDEFGH"
    ov12 = "KLMNPQRSTVWY"
    s0 = []
    s1 = []
    s2 = []
    for b in range(B):
        p_base = rand_protein(rng, 22)
        if b == 0:
            p_base = "AAAAAAA*" + p_base
        if b == 15:
            p_base = "YYYYYYY*" + p_base
        if b % 3 == 0:
            p_base = p_base + "*" + ov01
        s0.append(p_base)
        t1 = [rand_protein(rng, 14)]
        if b % 3 == 0:
            t1.append(ov01)
        if b % 4 == 0:
            t1.append(ov12)
        s1.append(join_tokens(t1))
        t2 = [rand_protein(rng, 14)]
        if b % 4 == 0:
            t2.append(ov12)
        s2.append(join_tokens(t2))

    # Build 5 epochs:
    # e1: (1,0) withdraws ov01 and ov12 from cohort1==0 (ov01 stays in s0, ov12 stays in s2!)
    s1_e1 = list(s1)
    for b in range(B):
        if c1[b] == 0:
            s1_e1[b] = rand_protein(rng, 12) if b != 4 else "-"
    # e2: repeated revision (1,0) unchanged!
    s1_e2 = list(s1_e1)
    # e3: (2,0) withdraws ov12 from cohort2==0 (for b=0,8 it is now gone from BOTH s1 and s2!)
    s2_e3 = list(s2)
    for b in range(B):
        if c2[b] == 0:
            s2_e3[b] = rand_protein(rng, 12)
    # e4: (1,0) re-introduces ov12 and ov01!
    s1_e4 = list(s1_e2)
    for b in range(B):
        if c1[b] == 0:
            s1_e4[b] = ov12 + "*" + ov01 + "*" + rand_protein(rng, 10)

    fixed_qs = [
        (100, "AAAAAAA"), (100, "YYYYYYY"), (100, ov01), (100, ov12),
        (75, ov12[:8] + "QQQ"), (85, ov01[:9] + "PP"), (90, "IIIIIFFFFF"),
        (90, "LLLLLFFFFF"), (100, ov12), (80, rand_protein(rng, 16)),
    ]
    epochs2 = [
        {"blocks": [s0, s1, s2], "queries": fixed_qs + [(80, s0[3][:12]), (85, s1[2][:10])]},
        {"refresh": 1, "revision": 0, "block": s1_e1, "queries": fixed_qs + [(75, s2[0][:10])]},
        {"refresh": 1, "revision": 0, "block": s1_e2, "queries": fixed_qs + [(100, s1_e1[0][:10])]},
        {"refresh": 2, "revision": 0, "block": s2_e3, "queries": fixed_qs + [(85, s2_e3[0][:10])]},
        {"refresh": 1, "revision": 0, "block": s1_e4, "queries": fixed_qs + [(95, ov12)]},
    ]
    validate_and_write_stream(p2, B, 5, 5, c1, c2, epochs2)
    paths["edge_withdrawal_and_overlap"] = p2

    # 3. Edge B=65 (just above 64-lane panel boundary), shuffled cohorts, T=3, L=4
    p3 = os.path.join(out_dir, "edge_b65_channel_boundary.stream")
    rng3 = random.Random(20703)
    B3 = 65
    c1_3 = [rng3.randrange(2) for _ in range(B3)]
    c2_3 = [rng3.randrange(2) for _ in range(B3)]
    fams = [rand_protein(rng3, 30) for _ in range(13)]
    b0 = [fams[b % 13] + "*" + rand_protein(rng3, 18) for b in range(B3)]
    b1 = [rand_protein(rng3, 16) if b % 5 else "-" for b in range(B3)]
    b2 = [rand_protein(rng3, 15) if b % 7 else "-" for b in range(B3)]
    cur3 = [list(b0), list(b1), list(b2)]
    q0_3 = sample_queries_from_bins(rng3, cur3, B3, 80, 0.35, 0.2, 0.1)
    b1_e1 = [rand_protein(rng3, 16) if c1_3[b] == 1 else b1[b] for b in range(B3)]
    cur3[1] = b1_e1
    q1_3 = sample_queries_from_bins(rng3, cur3, B3, 80, 0.35, 0.2, 0.1)
    b2_e2 = [rand_protein(rng3, 16) if c2_3[b] == 0 else b2[b] for b in range(B3)]
    cur3[2] = b2_e2
    q2_3 = sample_queries_from_bins(rng3, cur3, B3, 80, 0.35, 0.2, 0.1)
    epochs3 = [
        {"blocks": [b0, b1, b2], "queries": q0_3},
        {"refresh": 1, "revision": 1, "block": b1_e1, "queries": q1_3},
        {"refresh": 2, "revision": 0, "block": b2_e2, "queries": q2_3},
    ]
    validate_and_write_stream(p3, B3, 3, 4, c1_3, c2_3, epochs3)
    paths["edge_b65_channel_boundary"] = p3

    return paths


def generate_determinism_streams(out_dir: str):
    """Two streams with IDENTICAL reference histories across all 5 epochs, but COMPLETELY DIFFERENT queries."""
    rng = random.Random(20799)
    B, T, L = 48, 5, 4
    c1 = [rng.randrange(2) for _ in range(B)]
    c2 = [rng.randrange(2) for _ in range(B)]
    fams0 = [rand_protein(rng, 45) for _ in range(8)]
    fams1 = [rand_protein(rng, 25) for _ in range(6)]
    fams2 = [rand_protein(rng, 25) for _ in range(6)]
    s0 = [fams0[b % 8] + "*" + rand_protein(rng, 25) for b in range(B)]
    s1 = [fams1[(b * 3) % 6] + "*" + rand_protein(rng, 14) for b in range(B)]
    s2 = [fams2[(b * 5) % 6] + "*" + rand_protein(rng, 14) for b in range(B)]

    sched = [(1, 0), (2, 1), (1, 1), (2, 0)]
    ref_epochs = [{"blocks": [list(s0), list(s1), list(s2)]}]
    cur = [list(s0), list(s1), list(s2)]
    for s, c in sched:
        roster = c1 if s == 1 else c2
        fams = [rand_protein(rng, 25) for _ in range(6)]
        blk = list(cur[s])
        for b in range(B):
            if roster[b] == c:
                blk[b] = fams[(b * 7 + c) % 6] + "*" + rand_protein(rng, 14)
        cur[s] = blk
        ref_epochs.append({"refresh": s, "revision": c, "block": blk})

    rng_qa = random.Random(30101)
    rng_qc = random.Random(90909)
    epochs_a = []
    epochs_c = []
    cur_sim = [list(s0), list(s1), list(s2)]
    for e, rep in enumerate(ref_epochs):
        if e > 0:
            cur_sim[rep["refresh"]] = rep["block"]
        ea = dict(rep)
        ec = dict(rep)
        ea["queries"] = sample_queries_from_bins(rng_qa, cur_sim, B, 60, 0.4, 0.2, 0.1)
        ec["queries"] = sample_queries_from_bins(rng_qc, cur_sim, B, 95, 0.1, 0.1, 0.05)
        epochs_a.append(ea)
        epochs_c.append(ec)

    pa = os.path.join(out_dir, "det_stream_A.stream")
    pc = os.path.join(out_dir, "det_stream_C_diff_queries.stream")
    validate_and_write_stream(pa, B, T, L, c1, c2, epochs_a)
    validate_and_write_stream(pc, B, T, L, c1, c2, epochs_c)
    return {"det_A": pa, "det_C": pc}


def build_scored_regime(out_path: str, cfg: dict):
    """Generate one synthetic 5-epoch proteomics regime with rich shared domains, length skew,
    cross-source overlap, cohort structure, and non-stationary revisions."""
    rng = random.Random(cfg["seed"])
    B = cfg["B"]
    L = cfg["L"]
    T = 5

    # Hidden random bin permutation so bin ID order carries zero grouping signal
    perm = list(range(B))
    rng.shuffle(perm)

    # Cohort rosters (in logical bin ID order)
    c1_frac = cfg["c1_frac"]
    c2_frac = cfg["c2_frac"]
    c1 = [0] * B
    c2 = [0] * B
    p1 = list(range(B)); rng.shuffle(p1)
    p2 = list(range(B)); rng.shuffle(p2)
    n_c1_0 = int(round(B * c1_frac))
    n_c2_0 = int(round(B * c2_frac))
    for i, b in enumerate(p1):
        c1[b] = 0 if i < n_c1_0 else 1
    for i, b in enumerate(p2):
        c2[b] = 0 if i < n_c2_0 else 1

    # Helper to assign bins into families (optionally restricted within cohort or crossing cohorts)
    def assign_families(bin_list, fam_size):
        shuffled = list(bin_list)
        rng.shuffle(shuffled)
        n_fams = max(1, round(len(shuffled) / fam_size))
        fams = [[] for _ in range(n_fams)]
        for idx, b in enumerate(shuffled):
            fams[idx % n_fams].append(b)
        return fams

    # Variable length multipliers: clade-level skew (real variable proteome sizes) + per-bin jitter
    skew_min, skew_max = cfg["len_skew"]
    bin_jitter = [0.82 + 0.36 * rng.random() for _ in range(B)]

    # --- Source 0 (Static across all 5 epochs) ---
    s0_prots = [[] for _ in range(B)]
    # Primary family domains in Source 0 (with clade-level proteome length skew)
    s0_fams = assign_families(list(range(B)), cfg["s0_fam_size"])
    n_s0_fams = len(s0_fams)
    fam_scales = []
    for fi in range(n_s0_fams):
        u = (fi + 0.5) / max(1, n_s0_fams)
        fam_scales.append(skew_min * ((skew_max / skew_min) ** u))
    mean_fs = sum(fam_scales) / max(1, len(fam_scales))
    fam_scales = [x / mean_fs for x in fam_scales]
    rng.shuffle(fam_scales)

    bin_scale = [1.0] * B
    s0_fam_seqs = []
    for fi, members in enumerate(s0_fams):
        sc = fam_scales[fi]
        dom_len = max(25, int(round(cfg["s0_shared_len"] * sc)))
        dom1 = rand_protein(rng, dom_len)
        s0_fam_seqs.append(dom1)
        for b in members:
            bin_scale[b] = sc * bin_jitter[b]
            muts = 1 if (cfg["point_mut_prob"] > 0 and rng.random() < cfg["point_mut_prob"]) else 0
            s0_prots[b].append(mutate_protein(rng, dom1, muts))
        # Optional nested sub-clade tier within each super-family (true biological hierarchy)
        if cfg.get("s0_tier2_len", 0) > 0 and len(members) >= 4:
            sub_k = max(2, cfg["s0_tier2_fam_size"])
            for si in range(0, len(members), sub_k):
                sub_m = members[si:si + sub_k]
                if len(sub_m) >= 2:
                    t2_len = max(15, int(round(cfg["s0_tier2_len"] * sc)))
                    dom2 = rand_protein(rng, t2_len)
                    for b in sub_m:
                        s0_prots[b].append(dom2)

    # Private Source 0 proteins scaled with clade + bin jitter
    for b in range(B):
        plen = max(8, int(round(cfg["s0_priv_len"] * bin_scale[b])))
        s0_prots[b].append(rand_protein(rng, plen))

    # Track per-bin S0 domain sequence for controlled cross-source overlap
    bin_s0_dom = [""] * B
    for fi, members in enumerate(s0_fams):
        for b in members:
            bin_s0_dom[b] = s0_fam_seqs[fi]

    # Shared pool of cross-source (S1 <-> S2) overlapping accessions (NOT in S0!)
    ov12_len = cfg.get("ov12_len", 0)
    ov12_pool = [rand_protein(rng, ov12_len) for _ in range(max(1, B // 8))] if ov12_len > 0 else []
    bin_ov12_id = [b % len(ov12_pool) for b in perm] if ov12_pool else []

    # Build Source 1 and Source 2 family memberships (with optional nested sub-clade tier)
    def make_mutable_source_state(s_idx: int, roster, cross_cohort: bool, fam_size: int):
        t2_len = cfg.get("mut_tier2_len", 0)
        t2_k = max(2, cfg.get("mut_tier2_fam_size", 4))
        if cross_cohort:
            fams = assign_families(list(range(B)), fam_size)
            fam_seqs = [rand_protein(rng, cfg["mut_shared_len"]) for _ in fams]
            bin_fam = [0] * B
            sub_seqs = []
            bin_sub = [-1] * B
            for fi, members in enumerate(fams):
                for b in members:
                    bin_fam[b] = fi
                if t2_len > 0 and len(members) >= 4:
                    for si in range(0, len(members), t2_k):
                        sub_m = members[si:si + t2_k]
                        if len(sub_m) >= 2:
                            sid = len(sub_seqs)
                            sub_seqs.append(rand_protein(rng, t2_len))
                            for b in sub_m:
                                bin_sub[b] = sid
            return {"cross": True, "fams": fams, "fam_seqs": fam_seqs, "bin_fam": bin_fam,
                    "sub_seqs": sub_seqs, "bin_sub": bin_sub}
        else:
            state = {"cross": False, "cohort_fams": {}, "cohort_seqs": {},
                     "cohort_sub_seqs": {}, "bin_fam": [0] * B, "bin_sub": [-1] * B}
            for cval in (0, 1):
                members_c = [b for b in range(B) if roster[b] == cval]
                fams = assign_families(members_c, fam_size)
                seqs = [rand_protein(rng, cfg["mut_shared_len"]) for _ in fams]
                sseqs = []
                state["cohort_fams"][cval] = fams
                state["cohort_seqs"][cval] = seqs
                for fi, members in enumerate(fams):
                    for b in members:
                        state["bin_fam"][b] = fi
                    if t2_len > 0 and len(members) >= 4:
                        for si in range(0, len(members), t2_k):
                            sub_m = members[si:si + t2_k]
                            if len(sub_m) >= 2:
                                sid = len(sseqs)
                                sseqs.append(rand_protein(rng, t2_len))
                                for b in sub_m:
                                    state["bin_sub"][b] = sid
                state["cohort_sub_seqs"][cval] = sseqs
            return state

    st1 = make_mutable_source_state(1, c1, cfg["cross_cohort_mut"], cfg["mut_fam_size"])
    st2 = make_mutable_source_state(2, c2, cfg["cross_cohort_mut"], cfg["mut_fam_size"])

    def render_mutable_bin(b: int, s_idx: int, roster, state, epoch: int):
        prots = []
        # 1. Shared domain from this source's family
        if state["cross"]:
            dom = state["fam_seqs"][state["bin_fam"][b]]
            sub_id = state["bin_sub"][b]
            sub_dom = state["sub_seqs"][sub_id] if sub_id >= 0 else ""
        else:
            dom = state["cohort_seqs"][roster[b]][state["bin_fam"][b]]
            sub_id = state["bin_sub"][b]
            sub_dom = state["cohort_sub_seqs"][roster[b]][sub_id] if sub_id >= 0 else ""
        if dom:
            muts = 1 if (cfg["point_mut_prob"] > 0 and rng.random() < cfg["point_mut_prob"]) else 0
            prots.append(mutate_protein(rng, dom, muts))
        if sub_dom:
            prots.append(sub_dom)
        # 2. Private sequence in this source (scaled by bin length skew)
        plen = max(6, int(round(cfg["mut_priv_len"] * (0.4 + 0.6 * bin_scale[b]))))
        prots.append(rand_protein(rng, plen))
        # 3. Optional cross-source overlap with S0 (subset of S0 shared domain)
        ov0_len = cfg.get("ov0_len", 0)
        if ov0_len > 0 and rng.random() < cfg.get("ov0_prob", 0.0):
            s0d = bin_s0_dom[b]
            if len(s0d) >= ov0_len:
                st = rng.randint(0, len(s0d) - ov0_len)
                prots.append(s0d[st:st + ov0_len])
        # 4. Optional cross-source overlap between S1 and S2 (outside S0)
        if ov12_len > 0 and rng.random() < cfg.get("ov12_prob", 0.0):
            prots.append(ov12_pool[bin_ov12_id[b]])
        return join_tokens(prots)

    s0_tokens = [join_tokens(s0_prots[b]) for b in range(B)]
    s1_tokens = [render_mutable_bin(b, 1, c1, st1, 0) for b in range(B)]
    s2_tokens = [render_mutable_bin(b, 2, c2, st2, 0) for b in range(B)]

    cur = [list(s0_tokens), list(s1_tokens), list(s2_tokens)]
    epochs = [{
        "blocks": [list(s0_tokens), list(s1_tokens), list(s2_tokens)],
        "queries": sample_queries_from_bins(
            rng, cur, B, cfg["Q"], cfg["q_match"], cfg["q_uncert"], cfg["q_rep"]
        ),
    }]

    for step_idx, (s_ref, c_rev) in enumerate(cfg["schedule"], start=1):
        roster = c1 if s_ref == 1 else c2
        state = st1 if s_ref == 1 else st2
        active_bins = [b for b in range(B) if roster[b] == c_rev]

        # Revise family domains / memberships for the revised cohort!
        t2_len = cfg.get("mut_tier2_len", 0)
        t2_k = max(2, cfg.get("mut_tier2_fam_size", 4))
        if state["cross"]:
            new_seqs = [rand_protein(rng, cfg["mut_shared_len"]) for _ in state["fam_seqs"]]
            new_sub = [rand_protein(rng, t2_len) for _ in state["sub_seqs"]] if t2_len > 0 else []
            if cfg.get("membership_shift", False):
                n_f = len(state["fam_seqs"])
                for b in active_bins:
                    if rng.random() < 0.45:
                        state["bin_fam"][b] = (state["bin_fam"][b] + rng.randrange(1, max(2, n_f))) % n_f
            old_seqs, old_sub = state["fam_seqs"], state["sub_seqs"]
            state["fam_seqs"], state["sub_seqs"] = new_seqs, new_sub
            new_block = list(cur[s_ref])
            for b in active_bins:
                new_block[b] = render_mutable_bin(b, s_ref, roster, state, step_idx)
            state["fam_seqs"], state["sub_seqs"] = old_seqs, old_sub
        else:
            if cfg.get("membership_shift", False):
                fams = assign_families(active_bins, cfg["mut_fam_size"])
                state["cohort_fams"][c_rev] = fams
                sseqs = []
                for fi, members in enumerate(fams):
                    for b in members:
                        state["bin_fam"][b] = fi
                        state["bin_sub"][b] = -1
                    if t2_len > 0 and len(members) >= 4:
                        for si in range(0, len(members), t2_k):
                            sub_m = members[si:si + t2_k]
                            if len(sub_m) >= 2:
                                sid = len(sseqs)
                                sseqs.append(rand_protein(rng, t2_len))
                                for b in sub_m:
                                    state["bin_sub"][b] = sid
                state["cohort_sub_seqs"][c_rev] = sseqs
            else:
                state["cohort_sub_seqs"][c_rev] = [
                    rand_protein(rng, t2_len) for _ in state["cohort_sub_seqs"][c_rev]
                ]
            state["cohort_seqs"][c_rev] = [
                rand_protein(rng, cfg["mut_shared_len"]) for _ in state["cohort_fams"][c_rev]
            ]
            new_block = list(cur[s_ref])
            for b in active_bins:
                new_block[b] = render_mutable_bin(b, s_ref, roster, state, step_idx)

        cur[s_ref] = new_block
        epochs.append({
            "refresh": s_ref,
            "revision": c_rev,
            "block": new_block,
            "queries": sample_queries_from_bins(
                rng, cur, B, cfg["Q"], cfg["q_match"], cfg["q_uncert"], cfg["q_rep"]
            ),
        })

    validate_and_write_stream(out_path, B, T, L, c1, c2, epochs)


SCORED_REGIME_CONFIGS = [
    {
        "name": "regime_1_alternating_balanced",
        "seed": 207101,
        "B": 456, "L": 4,
        "c1_frac": 0.50, "c2_frac": 0.50,
        "len_skew": (0.58, 1.75),
        "s0_fam_size": 10, "s0_shared_len": 152, "s0_tier2_len": 80, "s0_tier2_fam_size": 5, "s0_priv_len": 49,
        "mut_fam_size": 10, "mut_shared_len": 60, "mut_tier2_len": 32, "mut_tier2_fam_size": 5, "mut_priv_len": 21,
        "cross_cohort_mut": False, "membership_shift": False,
        "point_mut_prob": 0.04,
        "ov0_len": 30, "ov0_prob": 0.35, "ov12_len": 18, "ov12_prob": 0.25,
        "schedule": [(1, 0), (2, 0), (1, 1), (2, 1)],
        "Q": 1000, "q_match": 0.25, "q_uncert": 0.20, "q_rep": 0.10,
    },
    {
        "name": "regime_2_L5_skewed_repeated",
        "seed": 207202,
        "B": 444, "L": 5,
        "c1_frac": 0.48, "c2_frac": 0.52,
        "len_skew": (0.55, 1.85),
        "s0_fam_size": 10, "s0_shared_len": 86, "s0_tier2_len": 45, "s0_tier2_fam_size": 5, "s0_priv_len": 28,
        "mut_fam_size": 10, "mut_shared_len": 36, "mut_tier2_len": 19, "mut_tier2_fam_size": 5, "mut_priv_len": 13,
        "cross_cohort_mut": False, "membership_shift": False,
        "point_mut_prob": 0.04,
        "ov0_len": 18, "ov0_prob": 0.30, "ov12_len": 12, "ov12_prob": 0.20,
        "schedule": [(1, 0), (1, 1), (2, 0), (1, 0)],
        "Q": 1000, "q_match": 0.22, "q_uncert": 0.18, "q_rep": 0.10,
    },
    {
        "name": "regime_3_overlap_withdrawal_storm",
        "seed": 207303,
        "B": 468, "L": 4,
        "c1_frac": 0.50, "c2_frac": 0.50,
        "len_skew": (0.58, 1.75),
        "s0_fam_size": 10, "s0_shared_len": 158, "s0_tier2_len": 82, "s0_tier2_fam_size": 5, "s0_priv_len": 48,
        "mut_fam_size": 10, "mut_shared_len": 53, "mut_tier2_len": 29, "mut_tier2_fam_size": 5, "mut_priv_len": 19,
        "cross_cohort_mut": False, "membership_shift": False,
        "point_mut_prob": 0.04,
        "ov0_len": 48, "ov0_prob": 0.55, "ov12_len": 24, "ov12_prob": 0.45,
        "schedule": [(2, 1), (1, 0), (2, 0), (1, 1)],
        "Q": 1000, "q_match": 0.24, "q_uncert": 0.20, "q_rep": 0.08,
    },
    {
        "name": "regime_4_cross_cohort_membership_drift",
        "seed": 207404,
        "B": 480, "L": 4,
        "c1_frac": 0.49, "c2_frac": 0.51,
        "len_skew": (0.56, 1.80),
        "s0_fam_size": 10, "s0_shared_len": 160, "s0_tier2_len": 85, "s0_tier2_fam_size": 5, "s0_priv_len": 50,
        "mut_fam_size": 16, "mut_shared_len": 50, "mut_tier2_len": 27, "mut_tier2_fam_size": 8, "mut_priv_len": 18,
        "cross_cohort_mut": True, "membership_shift": True,
        "point_mut_prob": 0.04,
        "ov0_len": 28, "ov0_prob": 0.30, "ov12_len": 16, "ov12_prob": 0.25,
        "schedule": [(1, 1), (2, 0), (2, 1), (1, 0)],
        "Q": 1000, "q_match": 0.22, "q_uncert": 0.22, "q_rep": 0.08,
    },
    {
        "name": "regime_5_high_B_heavy_tail",
        "seed": 207505,
        "B": 504, "L": 4,
        "c1_frac": 0.50, "c2_frac": 0.50,
        "len_skew": (0.48, 2.15),
        "s0_fam_size": 10, "s0_shared_len": 144, "s0_tier2_len": 78, "s0_tier2_fam_size": 5, "s0_priv_len": 47,
        "mut_fam_size": 10, "mut_shared_len": 64, "mut_tier2_len": 34, "mut_tier2_fam_size": 5, "mut_priv_len": 22,
        "cross_cohort_mut": False, "membership_shift": True,
        "point_mut_prob": 0.04,
        "ov0_len": 28, "ov0_prob": 0.25, "ov12_len": 16, "ov12_prob": 0.20,
        "schedule": [(1, 0), (2, 1), (1, 1), (2, 0)],
        "Q": 1000, "q_match": 0.20, "q_uncert": 0.18, "q_rep": 0.08,
    },
    {
        "name": "regime_6_burst_quarantine_L5_decoy",
        "seed": 207606,
        "B": 456, "L": 5,
        "c1_frac": 0.50, "c2_frac": 0.49,
        "len_skew": (0.56, 1.80),
        "s0_fam_size": 10, "s0_shared_len": 85, "s0_tier2_len": 45, "s0_tier2_fam_size": 5, "s0_priv_len": 28,
        "mut_fam_size": 10, "mut_shared_len": 37, "mut_tier2_len": 20, "mut_tier2_fam_size": 5, "mut_priv_len": 13,
        "cross_cohort_mut": False, "membership_shift": True,
        "point_mut_prob": 0.04,
        "ov0_len": 20, "ov0_prob": 0.35, "ov12_len": 12, "ov12_prob": 0.25,
        "schedule": [(2, 0), (2, 1), (2, 0), (1, 0)],
        "Q": 1200, "q_match": 0.12, "q_uncert": 0.18, "q_rep": 0.05,
    },
]


def generate_all(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "edge": generate_edge_streams(out_dir),
        "determinism": generate_determinism_streams(out_dir),
        "regimes": {},
    }
    for cfg in SCORED_REGIME_CONFIGS:
        p = os.path.join(out_dir, f"{cfg['name']}.stream")
        build_scored_regime(p, cfg)
        manifest["regimes"][cfg["name"]] = p
    return manifest


if __name__ == "__main__":
    import json, sys
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bme207-workloads"
    print(json.dumps(generate_all(out), indent=2))
