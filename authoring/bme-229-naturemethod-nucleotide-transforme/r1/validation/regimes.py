"""Independent hidden regime generator for shared DNA attention cache verification."""

import random

BASES = ["A", "T", "C", "G"]


def token_spans(tokenizer, dna):
    toks, tids = tokenizer.tokenize(dna)
    spans = [None]
    pos = 0
    for tok in toks[1:]:
        step = len(tok)
        if dna[pos : pos + step] != tok:
            raise ValueError(f"Token alignment mismatch at {pos}: {tok}")
        spans.append((pos, pos + step))
        pos += step
    if pos != len(dna):
        raise ValueError(f"Span end {pos} != len(dna) {len(dna)}")
    return toks, tids, spans


def _six_mer_indices(tids):
    return [i for i in range(1, len(tids)) if 3 <= tids[i] <= 4098]


def _draw_base_gc(rng, gc):
    at = 1.0 - gc
    return rng.choices(BASES, weights=[at * 0.5, at * 0.5, gc * 0.5, gc * 0.5])[0]


def _make_isochore_seq(rng, length, gc_left, gc_right):
    brk = rng.randint(length // 3, (2 * length) // 3)
    seq = [_draw_base_gc(rng, gc_left) for _ in range(brk)]
    seq += [_draw_base_gc(rng, gc_right) for _ in range(length - brk)]
    return seq


def _make_periodic_seq(rng, length, period, gc=0.5, mut_rate=0.14):
    unit = [_draw_base_gc(rng, gc) for _ in range(period)]
    seq = [unit[i % period] for i in range(length)]
    n_mut = int(length * mut_rate)
    for _ in range(n_mut):
        seq[rng.randrange(length)] = _draw_base_gc(rng, gc)
    return seq


def _make_intervals_spaced(rng, length, widths):
    total_w = sum(widths)
    slack = length - total_w - 16
    if slack < 0:
        raise ValueError("Widths exceed sequence length")
    cuts = sorted(rng.sample(range(slack + 1), 5))
    gaps = [
        cuts[0],
        cuts[1] - cuts[0],
        cuts[2] - cuts[1],
        cuts[3] - cuts[2],
        cuts[4] - cuts[3],
    ]
    pos = 4 + gaps[0]
    ivs = []
    for idx, width in enumerate(widths):
        a = pos
        b = a + width
        ivs.append((a, b))
        pos = b + 3 + gaps[idx + 1]
    return ivs


def validate_spec(tokenizer, spec):
    dna = spec["dna"]
    masks = spec["masks"]
    ivs = spec["intervals"]
    cap = spec["capacity"]
    assert 480 <= len(dna) <= 560, f"len(dna)={len(dna)}"
    assert set(dna).issubset(set("ATCGN")), "invalid DNA alphabet"
    _, tids, spans = token_spans(tokenizer, dna)
    n_tok = len(tids)
    assert 80 <= n_tok <= 125, f"N={n_tok}"
    assert cap == 30, f"capacity={cap}"
    assert len(masks) == 3
    for m in masks:
        assert len(m) == 12 and len(set(m)) == 12
        assert len({i % 5 for i in m}) >= 2
        for idx in m:
            assert 1 <= idx < n_tok and 3 <= tids[idx] <= 4098
    assert len(ivs) == 4
    prev_b = 0
    for a, b in ivs:
        assert isinstance(a, int) and isinstance(b, int)
        assert prev_b <= a < b <= len(dna), f"invalid intervals {ivs}"
        prev_b = b
        assert any(max(s, a) < min(e, b) for s, e in spans[1:])


def build_smoke_spec():
    return {
        "name": "smoke_interface",
        "seed": 1,
        "dna": "ACCGTANATGCCGTATATTG" * 4,
        "masks": [[1], [3], [4]],
        "intervals": [(1, 5), (22, 27), (40, 44), (66, 72)],
        "capacity": 6,
    }


OFFSET = 73840100

def loci(tokenizer):
    """Return ordered list of (regime_name, [5 panel_spec dicts])."""
    regimes = []

    # R01: genomic isochore baseline (panel 0 hits exact lower DNA length 480 -> N=81)
    r01 = []
    for k in range(5):
        seed = OFFSET + 81001 + k
        rng = random.Random(seed)
        length = 480 if k == 0 else rng.randint(492, 540)
        seq = _make_isochore_seq(rng, length, 0.34, 0.66)
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(45, 85) for _ in range(4)])
        r01.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R01_isochore_baseline", r01))

    # R02: GC-rich CpG islands
    r02 = []
    for k in range(5):
        seed = OFFSET + 81011 + k
        rng = random.Random(seed)
        length = rng.randint(498, 552)
        seq = []
        while len(seq) < length:
            if rng.random() < 0.35 and len(seq) + 2 <= length:
                seq.extend(["C", "G"])
            else:
                seq.append(rng.choices(BASES, weights=[0.11, 0.11, 0.39, 0.39])[0])
        if k % 2 == 1:
            seq[rng.randint(60, length - 60)] = "N"
        dna = "".join(seq[:length])
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(40, 90) for _ in range(4)])
        r02.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R02_gc_rich_cpg", r02))

    # R03: AT-rich homopolymer tracts
    r03 = []
    for k in range(5):
        seed = OFFSET + 81021 + k
        rng = random.Random(seed)
        length = rng.randint(486, 546)
        seq = [rng.choices(BASES, weights=[0.39, 0.39, 0.11, 0.11])[0] for _ in range(length)]
        for _ in range(8):
            st = rng.randint(0, length - 16)
            hl = rng.randint(8, 15)
            ch = rng.choice(["A", "T"])
            for j in range(st, st + hl):
                seq[j] = ch
        if k >= 2:
            seq[rng.randint(40, length - 40)] = "N"
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(40, 85) for _ in range(4)])
        r03.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R03_at_homopolymers", r03))

    # R04: short tandem repeats with point mutations
    r04 = []
    for k in range(5):
        seed = OFFSET + 81031 + k
        rng = random.Random(seed)
        length = rng.randint(492, 552)
        motifs = ["".join(rng.choice(BASES) for _ in range(m)) for m in (6, 9, 12)]
        seq = []
        while len(seq) < length:
            motif = rng.choice(motifs)
            rep = rng.randint(3, 6)
            seq.extend(list(motif * rep))
        seq = seq[:length]
        for _ in range(length // 8):
            seq[rng.randrange(length)] = rng.choice(BASES)
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(45, 90) for _ in range(4)])
        r04.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R04_tandem_repeats", r04))

    # R05: heavy N fragmentation pushing N to upper contract range (114..125)
    r05 = []
    for k in range(5):
        seed = OFFSET + 81041 + k
        rng = random.Random(seed)
        target_lo = 123 if k == 4 else 114
        while True:
            length = rng.randint(486, 534)
            seq = _make_isochore_seq(rng, length, 0.70, 0.30)
            n_pos = sorted(rng.sample(range(15, length - 15), rng.randint(8, 10)))
            for p_idx in n_pos:
                seq[p_idx] = "N"
            dna = "".join(seq)
            _, tids, _ = token_spans(tokenizer, dna)
            s6 = _six_mer_indices(tids)
            if target_lo <= len(tids) <= 125 and len(s6) >= 45:
                break
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(40, 80) for _ in range(4)])
        r05.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R05_heavy_n_fragmentation", r05))

    # R06: boundary-touching intervals on mid-6-mer offsets (b0==a1, b2==a3)
    r06 = []
    for k in range(5):
        seed = OFFSET + 81051 + k
        rng = random.Random(seed)
        length = rng.randint(498, 546)
        seq = _make_periodic_seq(rng, length, period=rng.choice([12, 15, 18]), gc=0.58, mut_rate=0.18)
        for _ in range(3):
            seq[rng.randint(30, length - 30)] = "N"
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        a0 = rng.randint(20, 50)
        b0 = a0 + rng.randint(55, 85)
        if b0 % 6 == 0:
            b0 += 3
        a1 = b0
        b1 = a1 + rng.randint(55, 85)
        a2 = b1 + rng.randint(25, 55)
        b2 = a2 + rng.randint(55, 85)
        if b2 % 6 == 0:
            b2 += 2
        a3 = b2
        b3 = min(length - 10, a3 + rng.randint(55, 85))
        ivs = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
        r06.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R06_boundary_touching", r06))

    # R07: narrow asymmetric intervals (two narrow 14-24 bp + two broad 100-135 bp)
    r07 = []
    for k in range(5):
        seed = OFFSET + 81061 + k
        rng = random.Random(seed)
        length = rng.randint(504, 552)
        seq = _make_isochore_seq(rng, length, 0.24, 0.74)
        for _ in range(2):
            seq[rng.randint(40, length - 40)] = "N"
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        widths = [
            rng.randint(14, 24),
            rng.randint(100, 135),
            rng.randint(14, 24),
            rng.randint(100, 135),
        ]
        if k % 2 == 1:
            widths = [widths[1], widths[0], widths[3], widths[2]]
        ivs = _make_intervals_spaced(rng, length, widths)
        r07.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R07_narrow_asymmetric", r07))

    # R08: edge-anchored intervals starting at 0 and ending at len(dna)
    r08 = []
    for k in range(5):
        seed = OFFSET + 81071 + k
        rng = random.Random(seed)
        length = rng.randint(492, 546)
        seq = _make_periodic_seq(rng, length, period=rng.choice([9, 13, 17]), gc=0.42, mut_rate=0.18)
        for _ in range(2):
            seq[rng.randint(50, length - 50)] = "N"
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        w0 = rng.randint(32, 65)
        w3 = rng.randint(32, 65)
        a1 = w0 + rng.randint(35, 70)
        b1 = a1 + rng.randint(55, 85)
        a2 = b1 + rng.randint(30, 65)
        b2 = min(length - w3 - 25, a2 + rng.randint(55, 85))
        ivs = [(0, w0), (a1, b1), (a2, b2), (length - w3, length)]
        r08.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R08_edge_anchored", r08))

    # R09: shared hotspot masks (9 shared across all 3 masked views)
    r09 = []
    for k in range(5):
        seed = OFFSET + 81081 + k
        rng = random.Random(seed)
        length = rng.randint(498, 546)
        seq = _make_isochore_seq(rng, length, 0.74, 0.26)
        for _ in range(2):
            seq[rng.randint(30, length - 30)] = "N"
        dna = "".join(seq)
        _, tids, _ = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        shared = rng.sample(s6, 9)
        rem = [x for x in s6 if x not in shared]
        masks = []
        for _ in range(3):
            extra = rng.sample(rem, 3)
            rem = [x for x in rem if x not in extra]
            masks.append(sorted(shared + extra))
        ivs = _make_intervals_spaced(rng, length, [rng.randint(45, 85) for _ in range(4)])
        r09.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R09_shared_hotspot_masks", r09))

    # R10: 36 completely disjoint masks (> K=30 capacity!), concentrated in intervals
    r10 = []
    for k in range(5):
        seed = OFFSET + 81091 + k
        rng = random.Random(seed)
        length = rng.randint(498, 552)
        seq = _make_periodic_seq(rng, length, period=rng.choice([18, 21, 24]), gc=0.52, mut_rate=0.20)
        for _ in range(2):
            seq[rng.randint(30, length - 30)] = "N"
        dna = "".join(seq)
        _, tids, spans = token_spans(tokenizer, dna)
        s6 = _six_mer_indices(tids)
        ivs = _make_intervals_spaced(rng, length, [rng.randint(60, 95) for _ in range(4)])
        in_iv = [i for i in s6 if any(max(spans[i][0], a) < min(spans[i][1], b) for a, b in ivs)]
        out_iv = [i for i in s6 if i not in in_iv]
        rng.shuffle(in_iv)
        rng.shuffle(out_iv)
        pool36 = (in_iv + out_iv)[:36]
        rng.shuffle(pool36)
        masks = [sorted(pool36[0:12]), sorted(pool36[12:24]), sorted(pool36[24:36])]
        r10.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R10_disjoint_interval_masks", r10))

    # R11: long sequences (panel 4 hits exact upper bound 560) + periodic N frame-shifts
    r11 = []
    for k in range(5):
        seed = OFFSET + 81101 + k
        rng = random.Random(seed)
        while True:
            length = 560 if k == 4 else rng.randint(542, 559)
            seq = _make_isochore_seq(rng, length, 0.28, 0.72)
            offsets = [71, 160, 257, 349, 443, 515]
            for off in offsets[: rng.randint(5, 6)]:
                pos = off + (k * 3) % 5
                if pos < length - 5:
                    seq[pos] = "N"
            dna = "".join(seq)
            _, tids, _ = token_spans(tokenizer, dna)
            s6 = _six_mer_indices(tids)
            if 104 <= len(tids) <= 124 and len(s6) >= 48:
                break
        masks = [sorted(rng.sample(s6, 12)) for _ in range(3)]
        ivs = _make_intervals_spaced(rng, length, [rng.randint(50, 95) for _ in range(4)])
        r11.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R11_long_frameshift", r11))

    # R12: chimeric multi-domain stress
    r12 = []
    for k in range(5):
        seed = OFFSET + 81111 + k
        rng = random.Random(seed)
        while True:
            length = rng.randint(516, 558)
            q = length // 4
            p1 = [rng.choices(BASES, weights=[0.1, 0.1, 0.4, 0.4])[0] for _ in range(q)]
            p2 = [rng.choices(BASES, weights=[0.4, 0.4, 0.1, 0.1])[0] for _ in range(q)]
            motif = "".join(rng.choice(BASES) for _ in range(6))
            p3 = list((motif * (q // 6 + 2))[:q])
            p4 = [_draw_base_gc(rng, 0.62) for _ in range(length - 3 * q)]
            seq = p1 + p2 + p3 + p4
            for off in [q - 2, 2 * q + 3, 3 * q - 1, 3 * q + 37]:
                if 10 <= off < length - 10:
                    seq[off] = "N"
            dna = "".join(seq)
            _, tids, _ = token_spans(tokenizer, dna)
            s6 = _six_mer_indices(tids)
            if 98 <= len(tids) <= 122 and len(s6) >= 48:
                break
        shared = rng.sample(s6, 5)
        rem = [x for x in s6 if x not in shared]
        masks = []
        for _ in range(3):
            ex = rng.sample(rem, 7)
            rem = [x for x in rem if x not in ex]
            masks.append(sorted(shared + ex))
        a0 = rng.randint(10, 30)
        b0 = a0 + rng.randint(18, 28)
        a1 = b0
        b1 = a1 + rng.randint(95, 130)
        a2 = b1 + rng.randint(40, 75)
        b2 = a2 + rng.randint(55, 85)
        a3 = b2 + rng.randint(35, 65)
        b3 = min(length, a3 + rng.randint(60, 95))
        ivs = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
        r12.append({"seed": seed, "dna": dna, "masks": masks, "intervals": ivs, "capacity": 30})
    regimes.append(("R12_chimeric_multistress", r12))

    for _, specs in regimes:
        for spec in specs:
            validate_spec(tokenizer, spec)

    return regimes


def build_regime_specs(tokenizer):
    sources = loci(tokenizer)
    # Distinct masking schedules crossed with pairs of sequence/annotation stresses.
    groups = [
        ('R1_shift', 1, 11), ('R2_hotspot', 2, 9), ('R3_partition', 3, 10),
        ('R4_sweep', 4, 8), ('R5_switch', 5, 7), ('R6_boundary', 6, 12)
    ]
    result = []
    for name, left, right in groups:
        streams = []
        for j in range(4):
            base = sources[(left if j % 2 == 0 else right)-1][1][j]
            _, ids, spans = token_spans(tokenizer, base['dna'])
            six = _six_mer_indices(ids)
            edges = [b for pair in base['intervals'] for b in pair]
            boundary = sorted(six, key=lambda i: min(abs(spans[i][0]-b) for b in edges))
            rng = random.Random(base['seed'] + 3000007)
            # Pair each locus stratum with a fixed frozen encoder across resamplings.
            base = dict(base, seed=base["seed"] - OFFSET + 1937000)
            stream = [base]
            for epoch in range(1, 4):
                if name == 'R1_shift':
                    masks = [rng.sample(six, 12) for _ in range(3)]
                elif name == 'R2_hotspot':
                    pool = rng.sample(six, 22)
                    masks = [pool[:7]+pool[7+5*v:12+5*v] for v in range(3)]
                elif name == 'R3_partition':
                    pool = rng.sample(six, 36)
                    masks = [pool[v*12:v*12+12] for v in range(3)]
                elif name == 'R4_sweep':
                    masks = []
                    for view in range(3):
                        start = (epoch*len(six)//4+view*10) % len(six)
                        masks.append(rng.sample((six+six)[start:start+18], 12))
                elif name == 'R5_switch':
                    pool = six[:len(six)//2] if epoch%2 else six[len(six)//2:]
                    masks = [rng.sample(pool, 12) for _ in range(3)]
                else:
                    masks = [rng.sample(boundary[:32], 12) for _ in range(3)]
                spec = dict(base, masks=[sorted(row) for row in masks])
                validate_spec(tokenizer, spec)
                stream.append(spec)
            streams.append(stream)
        result.append((name, streams))
    return result
