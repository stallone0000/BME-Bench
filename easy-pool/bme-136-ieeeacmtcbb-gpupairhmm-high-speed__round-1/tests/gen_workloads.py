#!/usr/bin/env python3
"""Independent hidden workload generator for streaming multi-tile PairHMM verification."""
import random
from pathlib import Path

BASES = "ACGT"

REGIME_NAMES = [
    "R01_germline_indel_flanks",
    "R02_somatic_subclone_emergence",
    "R03_str_tandem_repeat_locus",
    "R04_deep_underflow_long_reads",
    "R05_masked_N_ambiguous_panel",
    "R06_tight_cache_eviction",
    "R07_multimodal_length_stragglers",
    "R08_cyclic_allele_recurrence",
    "R09_homopolymer_duplicate_panel",
    "R10_gradual_drift_turnover",
    "R11_extreme_read_seam_edges",
    "R12_large_high_density_panel",
]


def rand_seq(rng: random.Random, length: int, n_prob: float = 0.0) -> str:
    out = []
    for _ in range(length):
        if n_prob > 0.0 and rng.random() < n_prob:
            out.append("N")
        else:
            out.append(BASES[rng.randrange(4)])
    return "".join(out)


def mutate_flank(rng: random.Random, template: str, target_len: int,
                 snps: int = 6, n_prob: float = 0.0,
                 motif: str | None = None, from_left: bool = True) -> str:
    s = list(template)
    diff = target_len - len(s)
    if diff > 0:
        ins_pos = rng.randrange(max(1, len(s) // 4), max(2, (3 * len(s)) // 4))
        if motif:
            ins = (motif * ((diff // len(motif)) + 2))[:diff]
        else:
            ins = rand_seq(rng, diff, n_prob)
        s[ins_pos:ins_pos] = list(ins)
    elif diff < 0:
        del_len = -diff
        max_start = max(1, len(s) - del_len - 4)
        del_pos = rng.randrange(max(1, len(s) // 5), max(2, min(max_start, (3 * len(s)) // 4)))
        del s[del_pos:del_pos + del_len]
    while len(s) < target_len:
        s.insert(len(s) // 2, BASES[rng.randrange(4)])
    if len(s) > target_len:
        s = s[:target_len]
    edge_idx = (len(s) - 1) if from_left else 0
    for k in range(snps):
        if k == 0:
            pos = edge_idx
        elif k == 1 and len(s) > 4:
            pos = (len(s) - 2) if from_left else 1
        else:
            pos = rng.randrange(len(s))
        if n_prob > 0.0 and rng.random() < n_prob * 3.0:
            s[pos] = "N"
        else:
            choices = [b for b in BASES if b != s[pos]]
            s[pos] = choices[rng.randrange(len(choices))]
    return "".join(s)


def make_unique_alleles(rng: random.Random, template: str, lengths: list[int],
                        snps: int = 6, n_prob: float = 0.0,
                        motif: str | None = None, from_left: bool = True,
                        existing: set[str] | None = None) -> list[str]:
    seen = set(existing) if existing else set()
    res = []
    for L in lengths:
        for _ in range(80):
            cand = mutate_flank(rng, template, L, snps=snps, n_prob=n_prob,
                                motif=motif, from_left=from_left)
            if cand not in seen:
                seen.add(cand)
                res.append(cand)
                break
        else:
            raise RuntimeError("Failed to generate unique allele")
    return res


def make_reads(rng: random.Random, base_hap: str, read_lens: list[int],
               q_range=(18, 38), id_range=(22, 40), gap_range=(6, 14),
               err_rate: float = 0.03, n_prob: float = 0.0,
               force_mismatch: bool = False) -> list[tuple[str, str, str, str, str]]:
    reads = []
    n = len(base_hap)
    for m in read_lens:
        if m <= n:
            start = rng.randrange(0, n - m + 1)
            rseq = list(base_hap[start:start + m])
        else:
            rseq = list(base_hap) + list(rand_seq(rng, m - n, n_prob))
        for i in range(m):
            if force_mismatch:
                if rng.random() < 0.85:
                    choices = [b for b in BASES if b != rseq[i]]
                    rseq[i] = choices[rng.randrange(len(choices))]
            elif n_prob > 0.0 and ((i in (0, 127, 128, m - 1) and rng.random() < 0.35) or rng.random() < n_prob):
                rseq[i] = "N"
            elif rng.random() < err_rate:
                choices = [b for b in BASES if b != rseq[i]]
                rseq[i] = choices[rng.randrange(len(choices))]
        qs = "".join(chr(33 + rng.randint(*q_range)) for _ in range(m))
        inss = "".join(chr(33 + rng.randint(*id_range)) for _ in range(m))
        dels = "".join(chr(33 + rng.randint(*id_range)) for _ in range(m))
        gaps = "".join(chr(33 + rng.randint(*gap_range)) for _ in range(m))
        reads.append(("".join(rseq), qs, inss, dels, gaps))
    return reads


def pick_pairs(rng: random.Random, lefts: list[str], rights: list[str],
               count: int, allow_dups: bool = False,
               min_degree: int = 4, max_len_diff: int = 36) -> list[tuple[str, str]]:
    pairs = []
    seen = set()
    l_by_len = sorted(range(len(lefts)), key=lambda i: len(lefts[i]))
    r_by_len = sorted(range(len(rights)), key=lambda i: len(rights[i]))

    for rep in range(min_degree):
        for k in range(max(len(lefts), len(rights))):
            if len(pairs) >= count:
                return pairs
            li = l_by_len[k % len(lefts)]
            r_rank = (k + rep * 2 - 2 + rng.randint(-2, 2)) % len(rights)
            ri = r_by_len[r_rank]
            key = (li, ri)
            if allow_dups or key not in seen:
                seen.add(key)
                pairs.append((lefts[li], rights[ri]))

    attempts = 0
    while len(pairs) < count and attempts < count * 40:
        attempts += 1
        li = rng.randrange(len(lefts))
        ri = rng.randrange(len(rights))
        if abs(len(lefts[li]) - len(rights[ri])) > max_len_diff and attempts < count * 20:
            continue
        key = (li, ri)
        if allow_dups or key not in seen:
            seen.add(key)
            pairs.append((lefts[li], rights[ri]))
    return pairs


def generate_regime_stream(regime_idx: int, stream_rep: int) -> dict:
    seed = 1365000 + regime_idx * 1009 + stream_rep * 97
    rng = random.Random(seed)
    E = 7

    # 12 distinct biomedical sequencing / active-region streaming regimes
    # Keep read counts realistic (2-3 on most regimes, 6 on R11 seam-edge regime) for fast exact CPU verification
    if regime_idx == 0:
        # R01: germline indel flanks around conserved central anchor
        read_lens = [96, 208] if stream_rep == 0 else [128, 224]
        K_cap = 56
        base_L, anchor_len = 192, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 152
        indel_spread = 25
        q_cfg = ((16, 38), (20, 40), (6, 14), 0.03, 0.0, False)
        motif = None
        mode = "cohort_growth"
    elif regime_idx == 1:
        # R02: somatic subclone emergence in staged waves
        read_lens = [72, 129, 240] if stream_rep == 0 else [88, 128, 232]
        K_cap = 58
        base_L, anchor_len = 188, 24
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 154
        indel_spread = 25
        q_cfg = ((14, 36), (18, 38), (5, 13), 0.04, 0.0, False)
        motif = None
        mode = "subclone"
    elif regime_idx == 2:
        # R03: STR tandem repeat locus + high gap-extension variance
        read_lens = [110, 216] if stream_rep == 0 else [104, 224]
        K_cap = 56
        base_L, anchor_len = 196, 20
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 152
        indel_spread = 26
        q_cfg = ((12, 34), (10, 24), (1, 6), 0.04, 0.0, False)
        motif = "CA" if stream_rep == 0 else "ATG"
        mode = "cohort_growth"
    elif regime_idx == 3:
        # R04: deep binary64 underflow on long high-Q 2-tile reads
        read_lens = [228, 256] if stream_rep == 0 else [220, 252]
        K_cap = 56
        base_L, anchor_len = 200, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 152
        indel_spread = 25
        q_cfg = ((32, 42), (34, 44), (8, 16), 0.05, 0.0, True)
        motif = None
        mode = "cohort_growth"
    elif regime_idx == 4:
        # R05: masked N-base ambiguous panel
        read_lens = [96, 128, 204] if stream_rep == 0 else [92, 129, 212]
        K_cap = 56
        base_L, anchor_len = 186, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 152
        indel_spread = 25
        q_cfg = ((10, 36), (16, 36), (4, 14), 0.03, 0.06, False)
        motif = None
        mode = "masked_n"
    elif regime_idx == 5:
        # R06: tight cache eviction pressure (K_cap = 42)
        read_lens = [100, 216] if stream_rep == 0 else [96, 228]
        K_cap = 42
        base_L, anchor_len = 190, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 14, 6, 5, 11, 4
        H_target = 154
        indel_spread = 24
        q_cfg = ((15, 38), (20, 40), (6, 14), 0.03, 0.0, False)
        motif = None
        mode = "drift"
    elif regime_idx == 6:
        # R07: multimodal length stragglers (wide length spread stressing W + S)
        read_lens = [120, 232] if stream_rep == 0 else [112, 240]
        K_cap = 58
        base_L, anchor_len = 204, 24
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 12, 4
        H_target = 154
        indel_spread = 26
        q_cfg = ((14, 38), (18, 38), (5, 14), 0.03, 0.0, False)
        motif = None
        mode = "multimodal"
    elif regime_idx == 7:
        # R08: cyclic allele recurrence (alternating odd/even epochs)
        read_lens = [80, 129, 224] if stream_rep == 0 else [76, 128, 236]
        K_cap = 62
        base_L, anchor_len = 192, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 14, 6, 5, 11, 4
        H_target = 154
        indel_spread = 25
        q_cfg = ((16, 38), (20, 40), (6, 15), 0.03, 0.0, False)
        motif = None
        mode = "cyclic"
    elif regime_idx == 8:
        # R09: homopolymer indel burst + explicit duplicate candidates
        read_lens = [90, 196] if stream_rep == 0 else [86, 204]
        K_cap = 56
        base_L, anchor_len = 184, 20
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 156
        indel_spread = 24
        q_cfg = ((8, 32), (5, 15), (1, 8), 0.05, 0.0, False)
        motif = "AAAA" if stream_rep == 0 else "TTTT"
        mode = "homopolymer_dups"
    elif regime_idx == 9:
        # R10: gradual drift / allele turnover
        read_lens = [104, 240] if stream_rep == 0 else [98, 236]
        K_cap = 52
        base_L, anchor_len = 196, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 14, 6, 5, 11, 4
        H_target = 154
        indel_spread = 25
        q_cfg = ((16, 38), (18, 40), (5, 14), 0.03, 0.0, False)
        motif = None
        mode = "drift"
    elif regime_idx == 10:
        # R11: extreme read length & tile/lane seam edges (R=6)
        read_lens = [1, 4, 127, 128, 129, 256] if stream_rep == 0 else [2, 3, 126, 128, 129, 255]
        K_cap = 56
        base_L, anchor_len = 190, 22
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 15, 6, 5, 11, 4
        H_target = 152
        indel_spread = 25
        q_cfg = ((4, 42), (5, 44), (1, 16), 0.04, 0.02, False)
        motif = None
        mode = "cohort_growth"
    else:
        # R12: high-density large panel near contract limits
        read_lens = [128, 224, 256] if stream_rep == 0 else [129, 220, 256]
        K_cap = 62
        base_L, anchor_len = 208, 24
        init_core, new_per_ep, deg2_short, full_singles, half_singles = 16, 6, 5, 11, 4
        H_target = 160
        indel_spread = 26
        q_cfg = ((14, 40), (16, 42), (3, 15), 0.04, 0.01, False)
        motif = None
        mode = "large"

    n_prob = q_cfg[4]
    tmpl_L = rand_seq(rng, base_L, n_prob=0.0)
    tmpl_R = rand_seq(rng, base_L, n_prob=0.0)
    anchor = rand_seq(rng, anchor_len, n_prob=0.0)

    def sample_core_lens(cnt: int) -> list[int]:
        lens = []
        for k in range(cnt):
            if mode == "multimodal":
                clusters = [base_L - indel_spread, base_L, base_L + indel_spread]
                L = clusters[k % 3] + rng.randint(-3, 3)
            else:
                L = base_L + rng.randint(-indel_spread, indel_spread)
            lens.append(max(50, min(244, L)))
        return lens

    seen_L: set[str] = set()
    seen_R: set[str] = set()

    total_pool = init_core + new_per_ep * E + 16
    pool_L = make_unique_alleles(rng, tmpl_L, sample_core_lens(total_pool), snps=7, n_prob=n_prob,
                                 motif=motif, from_left=True, existing=seen_L)
    seen_L.update(pool_L)
    pool_R = make_unique_alleles(rng, tmpl_R, sample_core_lens(total_pool), snps=7, n_prob=n_prob,
                                 motif=motif, from_left=False, existing=seen_R)
    seen_R.update(pool_R)

    if mode == "masked_n" and len(pool_L) >= 2:
        s0 = list(pool_L[0])
        s0[-3] = "N" if s0[-3] != "N" else "A"
        cand = "".join(s0)
        if cand not in seen_L:
            pool_L[1] = cand
            seen_L.add(cand)

    ref_hap = pool_L[0] + anchor + pool_R[0]
    reads = make_reads(rng, ref_hap, read_lens,
                       q_range=q_cfg[0], id_range=q_cfg[1], gap_range=q_cfg[2],
                       err_rate=q_cfg[3], n_prob=q_cfg[4], force_mismatch=q_cfg[5])

    epochs = []
    for ep in range(E):
        win_cap = min(20, K_cap // 2 - 1)
        if mode == "drift":
            start = ep * 4
            win = min(win_cap, init_core + 3)
            act_L = pool_L[start:start + win]
            act_R = pool_R[start:start + win]
        elif mode == "cyclic":
            core_end = init_core - 3
            even_L = pool_L[core_end:core_end + new_per_ep]
            odd_L = pool_L[core_end + new_per_ep:core_end + 2 * new_per_ep]
            even_R = pool_R[core_end:core_end + new_per_ep]
            odd_R = pool_R[core_end + new_per_ep:core_end + 2 * new_per_ep]
            extra_start = core_end + 2 * new_per_ep
            ent_start = max(0, (ep - 1) * 3)
            ent_end = ent_start + (3 if ep >= 2 else 0)
            act_L = pool_L[:core_end] + (even_L if ep % 2 == 0 else odd_L) + pool_L[extra_start + ent_start:extra_start + ent_end]
            act_R = pool_R[:core_end] + (even_R if ep % 2 == 0 else odd_R) + pool_R[extra_start + ent_start:extra_start + ent_end]
        else:
            end_i = init_core + ep * new_per_ep
            start_i = max(0, end_i - win_cap)
            act_L = pool_L[start_i:end_i]
            act_R = pool_R[start_i:end_i]

        # 1) Short truncated degree-2 transient artifacts (len < base_L - 25):
        #    Ungated deg>=2 / LRU caches admit these & blow up C; value-gated caches reject them!
        short_lens_L = [max(45, base_L - 30 - rng.randint(0, 18)) for _ in range(deg2_short)]
        short_lens_R = [max(45, base_L - 30 - rng.randint(0, 18)) for _ in range(deg2_short)]
        sL = make_unique_alleles(rng, tmpl_L, short_lens_L, snps=8, n_prob=n_prob, motif=motif, from_left=True, existing=seen_L)
        seen_L.update(sL)
        sR = make_unique_alleles(rng, tmpl_R, short_lens_R, snps=8, n_prob=n_prob, motif=motif, from_left=False, existing=seen_R)
        seen_R.update(sR)

        # 2) Half-shared degree-1 transient artifacts paired with active core alleles
        hs_lens_L = [base_L - 12 + rng.randint(-18, 18) for _ in range(half_singles)]
        hs_lens_R = [base_L - 12 + rng.randint(-18, 18) for _ in range(half_singles)]
        hL = make_unique_alleles(rng, tmpl_L, hs_lens_L, snps=8, n_prob=n_prob, motif=motif, from_left=True, existing=seen_L)
        seen_L.update(hL)
        hR = make_unique_alleles(rng, tmpl_R, hs_lens_R, snps=8, n_prob=n_prob, motif=motif, from_left=False, existing=seen_R)
        seen_R.update(hR)

        # 3) Full-singleton chimeric/novel haplotypes with wide total length dispersion:
        #    Cutting blindly at n/2 creates huge 4-warp miss idle W (> 0.032),
        #    whereas warp-aware singleton cut packing aligns them into 4-warp blocks (W ~ 0.020)!
        fs_haps = []
        for k in range(full_singles):
            # Spread total lengths across [2*base_L - 110, 2*base_L + 84]
            span = -110 + int((194 * k) / max(1, full_singles - 1)) + rng.randint(-4, 4)
            tot_len = max(120, min(508, 2 * base_L + anchor_len + span))
            fs_haps.append(rand_seq(rng, tot_len, n_prob=n_prob))

        trans_pairs = []
        # Degree-2 short artifacts paired with shorter active alleles so S stays balanced
        act_R_short = sorted(range(len(act_R)), key=lambda j: len(act_R[j]))
        act_L_short = sorted(range(len(act_L)), key=lambda j: len(act_L[j]))
        for idx_t in range(deg2_short):
            for d_rep in range(2):
                trans_pairs.append((sL[idx_t], act_R[act_R_short[(idx_t + d_rep) % min(6, len(act_R))]]))
                trans_pairs.append((act_L[act_L_short[(idx_t + d_rep) % min(6, len(act_L))]], sR[idx_t]))
        for idx_t in range(half_singles):
            ri = min(range(len(act_R)), key=lambda j: abs(len(act_R[j]) - len(hL[idx_t])) + ((j + idx_t) % 4) * 3)
            li = min(range(len(act_L)), key=lambda j: abs(len(act_L[j]) - len(hR[idx_t])) + ((j + idx_t) % 4) * 3)
            trans_pairs.append((hL[idx_t], act_R[ri]))
            trans_pairs.append((act_L[li], hR[idx_t]))

        max_core = 160 - len(trans_pairs) - len(fs_haps)
        n_core_haps = min(max_core, max(len(act_L) * 4, H_target - len(trans_pairs) - len(fs_haps)))
        allow_dups = (mode in ("homopolymer_dups", "large"))

        core_pairs = pick_pairs(rng, act_L, act_R, n_core_haps, allow_dups=allow_dups, min_degree=4, max_len_diff=34)
        all_pairs = core_pairs + trans_pairs
        if mode == "homopolymer_dups":
            for dup_i in range(4):
                all_pairs[-(dup_i + 1)] = core_pairs[dup_i]

        haps = [L + anchor + R for (L, R) in all_pairs] + fs_haps
        rng.shuffle(haps)
        assert 1 <= len(haps) <= 160
        assert all(2 <= len(h) <= 512 for h in haps)
        epochs.append(haps)

    return {
        "regime_idx": regime_idx,
        "regime": REGIME_NAMES[regime_idx],
        "rep": stream_rep,
        "R": len(reads),
        "E": E,
        "K_cap": K_cap,
        "reads": reads,
        "epochs": epochs,
    }


def generate_stress_edge_streams() -> list[dict]:
    """Adversarial numerical, tile-seam, underflow, N-base, duplicate, and boundary suite."""
    rng = random.Random(1369991)
    streams = []

    r1_lens = [1, 2, 3, 4, 127, 128, 129, 256]
    reads1 = []
    for m in r1_lens:
        seq = rand_seq(rng, m, n_prob=0.1)
        qs = "".join(chr(33 + rng.randint(4, 42)) for _ in range(m))
        inss = "".join(chr(33 + rng.randint(5, 44)) for _ in range(m))
        dels = "".join(chr(33 + rng.randint(5, 44)) for _ in range(m))
        gaps = "".join(chr(33 + rng.randint(1, 16)) for _ in range(m))
        reads1.append((seq, qs, inss, dels, gaps))
    h512 = rand_seq(rng, 512, n_prob=0.05)
    streams.append({
        "R": len(reads1), "E": 3, "K_cap": 1, "reads": reads1,
        "epochs": [
            ["AC", "GT", "AN", "NA", "ATG", "CGTA", h512, h512],
            ["AC", "NN", "CC", "GTT", h512[:256] + h512[256:]],
            ["AC", "GT", "TT", "ACGTACGT", h512],
        ],
    })

    m = 256
    reads2 = [
        ("A" * m, chr(33 + 42) * m, chr(33 + 44) * m, chr(33 + 44) * m, chr(33 + 16) * m),
        ("C" * m, chr(33 + 42) * m, chr(33 + 44) * m, chr(33 + 44) * m, chr(33 + 1) * m),
    ]
    hap_all_g = "G" * 300
    hap_all_t = "T" * 300
    hap_n_mid = ("G" * 149) + "NN" + ("T" * 149)
    streams.append({
        "R": 2, "E": 2, "K_cap": 4, "reads": reads2,
        "epochs": [
            [hap_all_g, hap_all_t, hap_n_mid, hap_all_g],
            [hap_all_g, hap_n_mid, "A" * 150 + "T" * 150],
        ],
    })

    reads3 = []
    for ml in [65, 128, 129, 255]:
        seq = ("A" * (ml // 2)) + ("T" * (ml - ml // 2))
        reads3.append((seq, chr(33 + 20) * ml, chr(33 + 5) * ml, chr(33 + 5) * ml, chr(33 + 1) * ml))
    ep3_0 = [("A" * (140 + k)) + ("T" * (140 + j)) for k in range(0, 12, 3) for j in range(0, 12, 3)]
    ep3_1 = ep3_0[:8] + [("A" * 146) + ("C" * 8) + ("T" * 146), ("N" * 200)]
    streams.append({
        "R": len(reads3), "E": 2, "K_cap": 96, "reads": reads3,
        "epochs": [ep3_0, ep3_1],
    })

    reads4 = make_reads(rng, rand_seq(rng, 200), [32, 128, 129, 200])
    L4 = [rand_seq(rng, 90 + i) for i in range(4)]
    R4 = [rand_seq(rng, 90 + i) for i in range(4)]
    ep4_base = [l + r for l in L4 for r in R4]
    streams.append({
        "R": len(reads4), "E": 12, "K_cap": 8, "reads": reads4,
        "epochs": [list(ep4_base) for _ in range(12)],
    })
    return streams


def generate_causality_and_isolation_suites() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    s0 = generate_regime_stream(0, 0)
    s1 = generate_regime_stream(5, 0)
    ca = dict(s0); ca["E"] = 4; ca["epochs"] = [list(e) for e in s0["epochs"][:4]]
    rng = random.Random(1367777)
    cb = dict(ca); cb["epochs"] = [list(e) for e in ca["epochs"][:3]] + [[rand_seq(rng, 320 + (i % 17)) for i in range(40)]]
    sa = dict(s0); sa["E"] = 3; sa["epochs"] = [list(e) for e in s0["epochs"][:3]]
    sb = dict(s1); sb["E"] = 3; sb["epochs"] = [list(e) for e in s1["epochs"][:3]]
    return [ca], [cb], [sa, sb], [sb, sa]


def write_streams(streams: list[dict], out_path: Path):
    lines = []
    for st in streams:
        lines.append(f"{st['R']} {st['E']} {st['K_cap']}")
        for rd in st["reads"]:
            lines.append(" ".join(rd))
        for haps in st["epochs"]:
            lines.append(str(len(haps)))
            lines.extend(haps)
    out_path.write_text("\n".join(lines) + "\n")


def generate_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    suite12 = [generate_regime_stream(r, rep) for r in range(12) for rep in range(2)]
    write_streams(suite12, out_dir / "suite12.in")
    write_streams(generate_stress_edge_streams(), out_dir / "stress_edge.in")
    ca, cb, oab, oba = generate_causality_and_isolation_suites()
    write_streams(ca, out_dir / "causal_a.in")
    write_streams(cb, out_dir / "causal_b.in")
    write_streams(oab, out_dir / "order_ab.in")
    write_streams(oba, out_dir / "order_ba.in")


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/pairhmm_workloads")
    generate_all(target)
    print(f"Generated hidden workloads in {target}")
