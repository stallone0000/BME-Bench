#!/usr/bin/env python3
"""
Independent synthetic homologous capture regime generator and exact CONTRACT.md scorer.
Strictly adheres to the generative model and acceptance definitions in CONTRACT.md.
"""
import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple

DNA = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def mutate_base(b: str, rng: random.Random) -> str:
    choices = [x for x in DNA if x != b]
    return rng.choice(choices)


def random_dna(length: int, gc: float, rng: random.Random) -> str:
    p_gc = gc * 0.5
    p_at = (1.0 - gc) * 0.5
    weights = [p_at, p_gc, p_gc, p_at]
    return "".join(rng.choices(DNA, weights=weights, k=length))


def inject_repeats(seq: str, motif_len: int, copies: int, count: int, rng: random.Random) -> str:
    s = list(seq)
    L = len(s)
    for _ in range(count):
        motif = "".join(rng.choice(DNA) for _ in range(motif_len))
        rep = motif * copies
        if len(rep) + 20 < L:
            pos = rng.randint(10, L - len(rep) - 10)
            s[pos : pos + len(rep)] = list(rep)
    return "".join(s)


def apply_snps(seq: str, positions: List[int], rng: random.Random) -> str:
    s = list(seq)
    for p in positions:
        if 0 <= p < len(s):
            s[p] = mutate_base(s[p], rng)
    return "".join(s)


def apply_internal_indel(seq: str, delta: int, gc: float, rng: random.Random) -> str:
    """Apply a phased structural insertion (delta > 0) or deletion (delta < 0) in the interior."""
    L = len(seq)
    pos = rng.randint(L // 3, (2 * L) // 3)
    if delta > 0:
        ins = random_dna(delta, gc, rng)
        return seq[:pos] + ins + seq[pos:]
    elif delta < 0:
        d = -delta
        if pos + d < L - 20:
            return seq[:pos] + seq[pos + d :]
    return seq


def sample_span(mean: float, sd: float, min_span: int, max_span: int, rng: random.Random) -> int:
    """Exact rounded normal (half-to-even) conditioned after rounding on [min_span, max_span]."""
    for _ in range(64):
        s = round(rng.gauss(mean, sd))
        if min_span <= s <= max_span:
            return s
    # Exact fallback if mean is far outside [min_span, max_span]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    max_lp = -1e300
    lps = []
    for s in range(min_span, max_span + 1):
        z1 = (s - 0.5 - mean) / sd
        z2 = (s + 0.5 - mean) / sd
        if z1 >= 0.0:
            p = 0.5 * (math.erfc(z1 * inv_sqrt2) - math.erfc(z2 * inv_sqrt2))
        elif z2 <= 0.0:
            p = 0.5 * (math.erfc(-z2 * inv_sqrt2) - math.erfc(-z1 * inv_sqrt2))
        else:
            p = 0.5 * (math.erf(z2 * inv_sqrt2) - math.erf(z1 * inv_sqrt2))
        lp = math.log(p) if p > 0.0 else (-0.5 * (0.5 * (z1 + z2)) ** 2 - 20.0)
        lps.append(lp)
        if lp > max_lp:
            max_lp = lp
    weights = [math.exp(lp - max_lp) for lp in lps]
    tot = sum(weights)
    u = rng.random() * tot
    c = 0.0
    for idx, w in enumerate(weights):
        c += w
        if u <= c:
            return min_span + idx
    return max_span


def sample_qualities(m: int, mode: str, rng: random.Random) -> List[int]:
    qs = []
    if mode == "standard":
        for i in range(m):
            base = 36 - int(10 * (i / max(1, m - 1)) ** 1.5)
            q = base + rng.randint(-6, 4)
            if rng.random() < 0.06:
                q = rng.randint(8, 16)
            qs.append(max(5, min(41, q)))
    elif mode == "low_decay":
        for i in range(m):
            frac = i / max(1, m - 1)
            base = 34 - int(24 * (frac ** 1.3))
            q = base + rng.randint(-5, 4)
            if rng.random() < 0.14:
                q = rng.randint(5, 11)
            qs.append(max(5, min(41, q)))
    elif mode == "noisy":
        for i in range(m):
            base = 28 - int(14 * (i / max(1, m - 1)))
            q = base + rng.randint(-8, 6)
            if rng.random() < 0.15:
                q = rng.randint(6, 12)
            qs.append(max(5, min(41, q)))
    else:  # high
        for i in range(m):
            base = 38 - int(6 * (i / max(1, m - 1)))
            q = base + rng.randint(-4, 3)
            qs.append(max(5, min(41, q)))
    return qs


def emit_end(template_oriented: str, m: int, gap: float, qs: List[int], rng: random.Random) -> Tuple[str, str]:
    """
    Emit a single read in its ORIGINAL sequencing direction.
    template_oriented must have at least m+1 bases starting from index 0 in the original direction.
    """
    u_gap = rng.random()
    if u_gap < 0.5 * gap:
        # Insertion at output index 1..m-2, consuming m-1 template bases
        ins_idx = rng.randint(1, m - 2)
        ins_base = rng.choice(DNA)
        pre = template_oriented[:ins_idx] + ins_base + template_oriented[ins_idx : m - 1]
    elif u_gap < gap:
        # Deletion skipping template offset 1..m-1, consuming m+1 template bases
        del_off = rng.randint(1, m - 1)
        pre = template_oriented[:del_off] + template_oriented[del_off + 1 : m + 1]
    else:
        pre = template_oriented[:m]

    assert len(pre) == m
    out = []
    for i in range(m):
        eps = 10.0 ** (-qs[i] / 10.0)
        if rng.random() < eps:
            out.append(mutate_base(pre[i], rng))
        else:
            out.append(pre[i])
    qstr = "".join(chr(q + 33) for q in qs)
    return "".join(out), qstr


@dataclass
class RegimeSpec:
    regime_id: int
    name: str
    tier: str  # "standard" or "extreme"
    L: int
    H: int
    n_range: Tuple[int, int]
    m_range: Tuple[int, int]
    path_len_range: Tuple[int, int]
    mean_range: Tuple[float, float]
    sd_range: Tuple[float, float]
    gap_range: Tuple[float, float]
    gc: float
    q_mode: str
    # Paralog & allele similarity structure
    shared_alleles_prob: float       # prob a non-locus-0 allele is identical to a locus-0 allele
    near_paralog_snps: Tuple[int, int]  # SNPs distinguishing paralogous locus backbones
    intra_locus_snps: Tuple[int, int]   # SNPs between distinct haplotypes at same locus
    phased_indel_range: Tuple[int, int] # magnitude of phased structural indels (0 = none)
    phased_indel_prob: float
    member_weights: Tuple[float, float, float]  # sampling probabilities for member 0, 1, 2
    repeat_motifs: int = 0
    freq_profile: str = "skewed_minor"
    conserved_frac: float = 0.55     # fraction of path length kept as identical conserved tract across paralogs


REGIMES: List[RegimeSpec] = [
    # 0 (standard): 2-locus paralogous gene conversion baseline
    RegimeSpec(0, "paralog_gene_conversion", "standard",
               L=2, H=4, n_range=(52, 74), m_range=(58, 70), path_len_range=(330, 420),
               mean_range=(195, 235), sd_range=(16, 26), gap_range=(0.12, 0.16),
               gc=0.50, q_mode="standard",
               shared_alleles_prob=0.34, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(0, 0), phased_indel_prob=0.0,
               member_weights=(0.33, 0.33, 0.34), freq_profile="skewed_minor", conserved_frac=0.52),
    # 1 (standard): Phased structural indels + tight insert distribution
    RegimeSpec(1, "phased_indel_tight_insert", "standard",
               L=2, H=5, n_range=(58, 82), m_range=(58, 70), path_len_range=(340, 430),
               mean_range=(200, 240), sd_range=(7, 11), gap_range=(0.12, 0.16),
               gc=0.48, q_mode="standard",
               shared_alleles_prob=0.34, near_paralog_snps=(1, 2), intra_locus_snps=(2, 4),
               phased_indel_range=(10, 20), phased_indel_prob=0.70,
               member_weights=(0.33, 0.33, 0.34), freq_profile="two_minor", conserved_frac=0.58),
    # 2 (EXTREME): 3-locus x 6-haplotype deep paralogy + rare alleles
    RegimeSpec(2, "deep_3locus_6hap_paralogy", "extreme",
               L=3, H=6, n_range=(95, 130), m_range=(55, 66), path_len_range=(350, 440),
               mean_range=(185, 225), sd_range=(18, 28), gap_range=(0.14, 0.18),
               gc=0.52, q_mode="noisy",
               shared_alleles_prob=0.36, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(6, 14), phased_indel_prob=0.25,
               member_weights=(0.33, 0.33, 0.34), freq_profile="multi_minor", conserved_frac=0.58),
    # 3 (standard): High instrument indel rate stress (gap 0.17-0.20)
    RegimeSpec(3, "high_instrument_indel", "standard",
               L=3, H=4, n_range=(78, 108), m_range=(58, 70), path_len_range=(330, 420),
               mean_range=(195, 235), sd_range=(16, 26), gap_range=(0.17, 0.20),
               gc=0.50, q_mode="standard",
               shared_alleles_prob=0.32, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(0, 0), phased_indel_prob=0.0,
               member_weights=(0.33, 0.33, 0.34), freq_profile="skewed_minor", conserved_frac=0.50),
    # 4 (standard): High haplotype diversity (2x6) + multiple minor alleles
    RegimeSpec(4, "high_diversity_2x6_minor", "standard",
               L=2, H=6, n_range=(76, 104), m_range=(60, 72), path_len_range=(350, 440),
               mean_range=(210, 255), sd_range=(18, 28), gap_range=(0.14, 0.18),
               gc=0.46, q_mode="standard",
               shared_alleles_prob=0.32, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(8, 16), phased_indel_prob=0.35,
               member_weights=(0.33, 0.33, 0.34), freq_profile="two_minor", conserved_frac=0.56),
    # 5 (EXTREME): 4-locus x 4-haplotype segmental duplication complex
    RegimeSpec(5, "four_locus_complex_4x4", "extreme",
               L=4, H=4, n_range=(100, 138), m_range=(54, 66), path_len_range=(330, 420),
               mean_range=(180, 220), sd_range=(16, 26), gap_range=(0.15, 0.19),
               gc=0.52, q_mode="noisy",
               shared_alleles_prob=0.36, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(8, 14), phased_indel_prob=0.30,
               member_weights=(0.33, 0.33, 0.34), freq_profile="skewed_minor", conserved_frac=0.56),
    # 6 (standard): Severe 3'-end quality decay & anchor dropout stress
    RegimeSpec(6, "low_quality_decay_dropouts", "standard",
               L=3, H=4, n_range=(78, 108), m_range=(60, 72), path_len_range=(330, 420),
               mean_range=(205, 248), sd_range=(18, 30), gap_range=(0.14, 0.18),
               gc=0.50, q_mode="low_decay",
               shared_alleles_prob=0.30, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(0, 0), phased_indel_prob=0.0,
               member_weights=(0.33, 0.33, 0.34), freq_profile="skewed_minor", conserved_frac=0.50),
    # 7 (EXTREME): Low & skewed trio coverage (Mendelian rescue stress)
    RegimeSpec(7, "low_skewed_trio_rescue", "extreme",
               L=2, H=5, n_range=(42, 62), m_range=(54, 66), path_len_range=(340, 430),
               mean_range=(185, 225), sd_range=(14, 24), gap_range=(0.14, 0.18),
               gc=0.50, q_mode="noisy",
               shared_alleles_prob=0.38, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(8, 14), phased_indel_prob=0.25,
               member_weights=(0.16, 0.44, 0.40), freq_profile="two_minor", conserved_frac=0.60),
    # 8 (standard): GC-rich + tandem repeat motifs (shifted minimizers & window edges)
    RegimeSpec(8, "gc_repeat_diagonal_shift", "standard",
               L=2, H=4, n_range=(56, 80), m_range=(62, 76), path_len_range=(360, 460),
               mean_range=(220, 265), sd_range=(18, 28), gap_range=(0.15, 0.19),
               gc=0.68, q_mode="standard",
               shared_alleles_prob=0.36, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(6, 14), phased_indel_prob=0.30,
               member_weights=(0.33, 0.33, 0.34), repeat_motifs=4, freq_profile="skewed_minor", conserved_frac=0.58),
    # 9 (standard): Long paths, long reads, wide insert variance
    RegimeSpec(9, "long_paths_wide_insert", "standard",
               L=3, H=5, n_range=(78, 108), m_range=(80, 96), path_len_range=(520, 680),
               mean_range=(300, 380), sd_range=(45, 66), gap_range=(0.14, 0.18),
               gc=0.42, q_mode="standard",
               shared_alleles_prob=0.30, near_paralog_snps=(2, 3), intra_locus_snps=(3, 6),
               phased_indel_range=(0, 0), phased_indel_prob=0.0,
               member_weights=(0.33, 0.33, 0.34), freq_profile="two_minor", conserved_frac=0.52),
    # 10 (EXTREME): Compound adversarial (high indels + low Q + gene conversion + phased indels)
    RegimeSpec(10, "compound_adversarial", "extreme",
               L=3, H=5, n_range=(84, 114), m_range=(52, 64), path_len_range=(330, 420),
               mean_range=(175, 215), sd_range=(9, 15), gap_range=(0.17, 0.20),
               gc=0.54, q_mode="low_decay",
               shared_alleles_prob=0.36, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(8, 16), phased_indel_prob=0.50,
               member_weights=(0.33, 0.33, 0.34), repeat_motifs=2, freq_profile="two_minor", conserved_frac=0.56),
    # 11 (standard): 4-locus mosaic duplication with rare allele transmission
    RegimeSpec(11, "four_locus_mosaic_4x3", "standard",
               L=4, H=3, n_range=(88, 118), m_range=(58, 70), path_len_range=(330, 420),
               mean_range=(195, 240), sd_range=(16, 26), gap_range=(0.15, 0.19),
               gc=0.50, q_mode="standard",
               shared_alleles_prob=0.30, near_paralog_snps=(2, 3), intra_locus_snps=(3, 5),
               phased_indel_range=(8, 14), phased_indel_prob=0.25,
               member_weights=(0.33, 0.33, 0.34), freq_profile="one_rare_3", conserved_frac=0.48),
]


def make_frequencies(H: int, profile: str, rng: random.Random) -> List[float]:
    if profile == "one_rare_3" and H == 3:
        r = rng.uniform(0.08, 0.13)
        mid = rng.uniform(0.25, 0.36)
        raw = [1.0 - r - mid, mid, r]
    elif profile == "skewed_minor":
        # 1 minor allele strictly < 0.145
        minor = rng.uniform(0.08, 0.13)
        rem = 1.0 - minor
        others = [rng.uniform(0.5, 1.5) for _ in range(H - 1)]
        s = sum(others)
        raw = [rem * x / s for x in others] + [minor]
    elif profile == "two_minor" and H >= 4:
        m1 = rng.uniform(0.07, 0.12)
        m2 = rng.uniform(0.08, 0.13)
        rem = 1.0 - m1 - m2
        others = [rng.uniform(0.5, 1.5) for _ in range(H - 2)]
        s = sum(others)
        raw = [rem * x / s for x in others] + [m1, m2]
    else:  # multi_minor (H=6)
        m1 = rng.uniform(0.06, 0.10)
        m2 = rng.uniform(0.07, 0.11)
        m3 = rng.uniform(0.08, 0.13)
        rem = 1.0 - m1 - m2 - m3
        others = [rng.uniform(0.6, 1.4) for _ in range(H - 3)]
        s = sum(others)
        raw = [rem * x / s for x in others] + [m1, m2, m3]
    rng.shuffle(raw)
    # Round to 6 decimals and ensure exact sum 1.0
    rounded = [round(x, 6) for x in raw]
    diff = round(1.0 - sum(rounded), 6)
    idx_max = max(range(H), key=lambda i: rounded[i])
    rounded[idx_max] = round(rounded[idx_max] + diff, 6)
    return rounded


def generate_family(spec: RegimeSpec, rng: random.Random):
    L, H = spec.L, spec.H
    m = rng.randint(*spec.m_range)
    base_len = rng.randint(max(2 * m + 30, spec.path_len_range[0]), spec.path_len_range[1])
    N = rng.randint(*spec.n_range)
    mean = round(rng.uniform(*spec.mean_range), 2)
    sd = round(rng.uniform(*spec.sd_range), 2)
    gap = round(rng.uniform(*spec.gap_range), 4)

    # Ancestral sequence shared across duplicated loci
    anc = random_dna(base_len, spec.gc, rng)
    if spec.repeat_motifs > 0:
        anc = inject_repeats(anc, rng.randint(3, 6), rng.randint(3, 5), spec.repeat_motifs, rng)

    # Build L*H phased paths with realistic segmental duplication & gene conversion.
    # Guarantee all H haplotypes WITHIN any single locus are distinct sequences,
    # while cross-locus gene conversion copies distinct haplotypes from locus 0!
    freqs = []
    paths = []
    locus0_paths = []

    # Define a conserved identical tract across paralogs (e.g. contiguous block of conserved_frac * base_len),
    # placing PSVs and intra-locus SNPs in the remaining variable zone(s)!
    cons_len = int(base_len * spec.conserved_frac)
    cons_start = rng.randint(0, base_len - cons_len)
    cons_end = cons_start + cons_len
    var_positions = [p for p in range(base_len) if p < cons_start or p >= cons_end]
    if len(var_positions) < 16:
        var_positions = list(range(base_len))

    for l in range(L):
        fl = make_frequencies(H, spec.freq_profile, rng)
        freqs.extend(fl)

        if l == 0:
            l_backbone = anc
        else:
            n_psnp = rng.randint(*spec.near_paralog_snps)
            pos = rng.sample(var_positions, min(n_psnp, len(var_positions))) if n_psnp > 0 else []
            l_backbone = apply_snps(anc, pos, rng)

        l_paths = []
        seen_in_locus = set()

        # Choose distinct shared haplotypes from locus 0 for l > 0
        shared_pool = []
        if l > 0:
            n_shared = sum(1 for _ in range(H) if rng.random() < spec.shared_alleles_prob)
            n_shared = min(n_shared, H)
            shared_pool = rng.sample(locus0_paths, n_shared)

        for h in range(H):
            if h < len(shared_pool):
                p = shared_pool[h]
                if p not in seen_in_locus:
                    seen_in_locus.add(p)
                    l_paths.append(p)
                    continue
            # Generate a distinct locus-specific haplotype (polymorphisms concentrated in var_positions)
            for _attempt in range(32):
                n_snp = rng.randint(*spec.intra_locus_snps)
                pos = rng.sample(var_positions, min(n_snp, len(var_positions))) if n_snp > 0 else []
                p = apply_snps(l_backbone, pos, rng)
                if spec.phased_indel_range[1] > 0 and rng.random() < spec.phased_indel_prob:
                    mag = rng.randint(*spec.phased_indel_range)
                    delta = mag if rng.random() < 0.5 else -mag
                    cand = apply_internal_indel(p, delta, spec.gc, rng)
                    if 2 * m + 2 <= len(cand) <= 900:
                        p = cand
                if p not in seen_in_locus:
                    break
            else:
                p = apply_snps(l_backbone, rng.sample(var_positions, min(4, len(var_positions))), rng)
            assert 2 * m + 2 <= len(p) <= 900
            seen_in_locus.add(p)
            l_paths.append(p)

        # Shuffle haplotype order within locus l so shared alleles can be major OR minor!
        rng.shuffle(l_paths)
        if l == 0:
            locus0_paths = list(l_paths)
        paths.extend(l_paths)

    # Sample family genotypes: (t0, u0, t1, u1) per locus
    def draw_h(l_idx: int) -> int:
        fl = freqs[l_idx * H : (l_idx + 1) * H]
        u = rng.random()
        c = 0.0
        for h in range(H - 1):
            c += fl[h]
            if u < c:
                return h
        return H - 1

    t0 = [draw_h(l) for l in range(L)]
    u0 = [draw_h(l) for l in range(L)]
    t1 = [draw_h(l) for l in range(L)]
    u1 = [draw_h(l) for l in range(L)]

    # Sample N fragments
    mw = spec.member_weights
    # Randomly permute which parent is low coverage in skewed regime 7
    if spec.regime_id == 7:
        perm = rng.choice([(0, 1, 2), (1, 0, 2), (2, 0, 1)])
        mw_eff = [0.0, 0.0, 0.0]
        mw_eff[perm[0]] = mw[0]
        mw_eff[perm[1]] = mw[1]
        mw_eff[perm[2]] = mw[2]
    else:
        mw_eff = list(mw)

    fragments = []
    true_cols = []
    true_loci = []
    is_minor = []

    for _ in range(N):
        # Choose member
        um = rng.random()
        if um < mw_eff[0]:
            member = 0
        elif um < mw_eff[0] + mw_eff[1]:
            member = 1
        else:
            member = 2

        # Uniform locus and uniform copy of that member
        b = rng.randrange(L)
        copy_idx = rng.randrange(2)
        if member == 0:
            h_true = t0[b] if copy_idx == 0 else u0[b]
        elif member == 1:
            h_true = t1[b] if copy_idx == 0 else u1[b]
        else:
            h_true = t0[b] if copy_idx == 0 else t1[b]

        col = b * H + h_true
        seq = paths[col]
        plen = len(seq)
        s = sample_span(mean, sd, 2 * m + 2, plen, rng)
        a = rng.randint(0, plen - s)
        right_end = a + s  # one past last included base

        # Read 1: forward from a, needs up to m+1 bases [a, a+m+1)
        t1_seg = seq[a : a + m + 1]
        # Read 2: reverse-complement starting at right_end-1 going left, needs [right_end-m-1, right_end)
        t2_seg = revcomp(seq[right_end - m - 1 : right_end])

        q1 = sample_qualities(m, spec.q_mode, rng)
        q2 = sample_qualities(m, spec.q_mode, rng)
        r1, qs1 = emit_end(t1_seg, m, gap, q1, rng)
        r2, qs2 = emit_end(t2_seg, m, gap, q2, rng)

        fragments.append((member, r1, qs1, r2, qs2))
        true_cols.append(col)
        true_loci.append(b)
        is_minor.append(freqs[col] < 0.145)

    truth = {
        "L": L,
        "H": H,
        "N": N,
        "t0": t0,
        "u0": u0,
        "t1": t1,
        "u1": u1,
        "true_cols": true_cols,
        "true_loci": true_loci,
        "is_minor": is_minor,
    }
    header = (L, H, N, mean, sd, gap)
    return header, freqs, paths, fragments, truth


def format_regime(spec: RegimeSpec, n_families: int, seed: int):
    rng = random.Random(seed)
    lines = [str(n_families)]
    truths = []
    for _ in range(n_families):
        header, freqs, paths, fragments, truth = generate_family(spec, rng)
        L, H, N, mean, sd, gap = header
        lines.append(f"{L} {H} {N} {mean} {sd} {gap}")
        for f, p in zip(freqs, paths):
            lines.append(f"{f:.6f} {p}")
        for member, r1, q1, r2, q2 in fragments:
            lines.append(f"{member} {r1} {q1} {r2} {q2}")
        truths.append(truth)
    return "\n".join(lines) + "\n", truths


def score_output(output_text: str, truths: List[dict]):
    """Exact CONTRACT.md probability-invariant check and 5-metric accumulator."""
    raw_lines = [ln.strip() for ln in output_text.splitlines() if ln.strip()]
    expected_lines = sum(t["N"] + 4 for t in truths)
    if len(raw_lines) != expected_lines:
        return None, f"Row count mismatch: got {len(raw_lines)}, expected {expected_lines}"

    loc_sum = 0.0
    path_sum = 0.0
    minor_sum = 0.0
    trans_sum = 0.0
    dosage_sum = 0.0
    n_frag = 0
    n_minor = 0
    n_trans = 0
    n_dosage = 0

    pos = 0
    for fam_idx, t in enumerate(truths):
        L, H, N = t["L"], t["H"], t["N"]
        K = L * H
        # Parse N origin rows
        for i in range(N):
            parts = raw_lines[pos].split()
            pos += 1
            if len(parts) != K:
                return None, f"Fam {fam_idx} origin row {i}: width {len(parts)} != {K}"
            vals = [float(x) for x in parts]
            if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in vals):
                return None, f"Fam {fam_idx} origin row {i}: out of [0,1] or non-finite"
            if abs(sum(vals) - 1.0) > 1e-6:
                return None, f"Fam {fam_idx} origin row {i}: sum {sum(vals)} != 1"

            # Location Brier
            q = [sum(vals[l * H : (l + 1) * H]) for l in range(L)]
            b = t["true_loci"][i]
            loc_err = 1.0 - 2.0 * q[b] + sum(x * x for x in q)
            loc_sum += loc_err

            # Path NLL
            j = t["true_cols"][i]
            p_err = -math.log(max(1e-6, vals[j]))
            path_sum += p_err
            n_frag += 1
            if t["is_minor"][i]:
                minor_sum += p_err
                n_minor += 1

        # Parse 4 copies rows
        copies = []
        for r in range(4):
            parts = raw_lines[pos].split()
            pos += 1
            if len(parts) != K:
                return None, f"Fam {fam_idx} copies row {r}: width {len(parts)} != {K}"
            vals = [float(x) for x in parts]
            if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in vals):
                return None, f"Fam {fam_idx} copies row {r}: out of [0,1] or non-finite"
            for l in range(L):
                blk = vals[l * H : (l + 1) * H]
                if abs(sum(blk) - 1.0) > 1e-6:
                    return None, f"Fam {fam_idx} copies row {r} locus {l}: sum {sum(blk)} != 1"
            copies.append(vals)

        true_rows = [t["t0"], t["u0"], t["t1"], t["u1"]]
        for l in range(L):
            e = []
            for r in range(4):
                vec = list(copies[r][l * H : (l + 1) * H])
                vec[true_rows[r][l]] -= 1.0
                e.append(vec)
            # Transmission: r in {0, 2}
            for r in (0, 2):
                trans_sum += sum(x * x for x in e[r])
                n_trans += 1
            # Dosage: (r, s) in {(0,1), (2,3), (0,2)}
            for r, s in ((0, 1), (2, 3), (0, 2)):
                dosage_sum += sum((e[r][h] + e[s][h]) ** 2 for h in range(H))
                n_dosage += 1

    return {
        "loc_sum": loc_sum, "n_frag": n_frag,
        "path_sum": path_sum,
        "minor_sum": minor_sum, "n_minor": n_minor,
        "trans_sum": trans_sum, "n_trans": n_trans,
        "dosage_sum": dosage_sum, "n_dosage": n_dosage,
        "Location": loc_sum / n_frag,
        "Path": path_sum / n_frag,
        "Minor": minor_sum / max(1, n_minor),
        "Transmission": trans_sum / n_trans,
        "Dosage": dosage_sum / n_dosage,
    }, None


if __name__ == "__main__":
    print(f"Defined {len(REGIMES)} regimes.")
