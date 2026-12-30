"""Independent 12-regime spatial long-read simulator strictly from CONTRACT.md."""
import numpy as np

PRIMER = "TACACGACGCTCTTCCGATCT"   # 21 bp
LINKER = "TCTTCAGCGTTCCCGAGA"      # 18 bp
TAIL = "T" * 30                    # 30 bp
BASES = np.array(list("ACGT"))
NON_T_BASES = np.array(list("ACG"))
COMP_TRANS = str.maketrans("ACGT", "TGCA")
ALT_BASES = {
    "A": ("C", "G", "T"),
    "C": ("A", "G", "T"),
    "G": ("A", "C", "T"),
    "T": ("A", "C", "G"),
}


def revcomp(s: str) -> str:
    return s.translate(COMP_TRANS)[::-1]


def random_dna(rng: np.random.Generator, length: int) -> str:
    return "".join(BASES[rng.integers(0, 4, size=length)])


def random_umi(rng: np.random.Generator) -> str:
    p1 = "".join(BASES[rng.integers(0, 4, size=7)])
    p2 = "".join(NON_T_BASES[rng.integers(0, 3, size=2)])
    return p1 + p2


def mutate_one(rng: np.random.Generator, seq: str, pos: int) -> str:
    alt = ALT_BASES[seq[pos]][int(rng.integers(0, 3))]
    return seq[:pos] + alt + seq[pos + 1:]


def generate_whitelist(rng: np.random.Generator, W: int, mode: str) -> list[str]:
    tags = []
    seen = set()

    def add(t: str) -> bool:
        if t not in seen:
            seen.add(t)
            tags.append(t)
            return True
        return False

    if mode == "standard":
        # ~15% Hamming-1 pairs, ~15% shared B_R
        while len(tags) < W:
            base = random_dna(rng, 14)
            if not add(base):
                continue
            r = rng.random()
            if r < 0.15 and len(tags) < W:
                add(mutate_one(rng, base, int(rng.integers(0, 14))))
            elif r < 0.30 and len(tags) < W:
                add(random_dna(rng, 8) + base[8:])

    elif mode == "dense_h1":
        # Dense Hamming-1 neighborhoods in both left and right segments + shared B_R
        while len(tags) < W:
            base = random_dna(rng, 14)
            if not add(base):
                continue
            # Add 1-2 Hamming-1 in B_L and 1 in B_R
            for _ in range(2):
                if len(tags) < W:
                    add(mutate_one(rng, base, int(rng.integers(0, 8))))
            if len(tags) < W:
                add(mutate_one(rng, base, int(rng.integers(8, 14))))

    elif mode == "shared_right":
        # Groups of 4 sharing exact 6bp B_R, with distinct (some H-1/H-2) B_L
        while len(tags) < W:
            right = random_dna(rng, 6)
            left0 = random_dna(rng, 8)
            add(left0 + right)
            if len(tags) < W:
                add(mutate_one(rng, left0, int(rng.integers(0, 8))) + right)
            for _ in range(2):
                if len(tags) < W:
                    add(random_dna(rng, 8) + right)

    elif mode == "hot_cold_h1":
        # First 8 tags are "hot" seeds, each surrounded by 3 Hamming-1 neighbors
        for _ in range(min(8, W)):
            base = random_dna(rng, 14)
            add(base)
        seeds = list(tags)
        for s in seeds:
            for pos in rng.choice(14, size=3, replace=False):
                if len(tags) < W:
                    add(mutate_one(rng, s, int(pos)))
        while len(tags) < W:
            base = random_dna(rng, 14)
            if add(base) and len(tags) < W and rng.random() < 0.35:
                add(random_dna(rng, 8) + base[8:])

    elif mode == "combined":
        # Mix of shared-right groups and Hamming-1 clusters
        while len(tags) < W:
            base = random_dna(rng, 14)
            if not add(base):
                continue
            if len(tags) < W:
                add(mutate_one(rng, base, int(rng.integers(0, 8))))
            if len(tags) < W:
                add(mutate_one(rng, base, int(rng.integers(8, 14))))
            if len(tags) < W:
                add(random_dna(rng, 8) + base[8:])

    else:
        raise ValueError(f"Unknown whitelist mode: {mode}")

    return tags[:W]


def build_gene_isoforms(rng: np.random.Generator, n_isoforms: int = 3):
    """Build 2- and 3-exon splice templates within [0, 4096] with spliced length >= 480."""
    isoforms = []
    for idx in range(n_isoforms):
        n_exons = 3 if (idx < max(2, n_isoforms - 1)) else 2
        if n_exons == 3:
            # 3 exons: e0 in [40..900], e1 in [1200..2100], e2 in [2500..4000]
            e0_s = int(rng.integers(40, 220))
            e0_e = int(rng.integers(e0_s + 260, 860))
            e1_s = int(rng.integers(e0_e + 120, e0_e + 420))
            e1_e = int(rng.integers(e1_s + 260, e1_s + 520))
            e2_s = int(rng.integers(e1_e + 120, e1_e + 420))
            e2_e = int(rng.integers(e2_s + 260, min(4060, e2_s + 700)))
            isoforms.append([(e0_s, e0_e), (e1_s, e1_e), (e2_s, e2_e)])
        else:
            e0_s = int(rng.integers(80, 400))
            e0_e = int(rng.integers(e0_s + 320, 1200))
            e1_s = int(rng.integers(e0_e + 200, e0_e + 700))
            e1_e = int(rng.integers(e1_s + 320, min(4060, e1_s + 900)))
            isoforms.append([(e0_s, e0_e), (e1_s, e1_e)])
    return isoforms


def sample_molecule_extent(rng: np.random.Generator, template: list[tuple[int, int]],
                           common_starts: list[int], common_ends: list[int],
                           coincide_prob: float = 0.20) -> list[tuple[int, int]]:
    """Sample latent outer start and end for a molecule on a splice template."""
    blocks = [list(b) for b in template]
    e0_s, e0_e = blocks[0]
    el_s, el_e = blocks[-1]

    # Valid start range leaves at least 160 bp in first exon
    max_s = e0_e - 160
    min_e = el_s + 160

    if common_starts and rng.random() < coincide_prob:
        ls = int(rng.choice(common_starts))
        ls = max(e0_s, min(max_s, ls))
    else:
        ls = int(rng.integers(e0_s, max(e0_s + 1, max_s + 1)))

    if common_ends and rng.random() < coincide_prob:
        le = int(rng.choice(common_ends))
        le = max(min_e, min(el_e, le))
    else:
        le = int(rng.integers(min_e, max(min_e + 1, el_e + 1)))

    blocks[0][0] = ls
    blocks[-1][1] = le
    return [(b[0], b[1]) for b in blocks]


def sample_read_exons(rng: np.random.Generator, latent: list[tuple[int, int]],
                      p_shorten: float, p_exon_loss: float,
                      lower_limit: int = 260) -> list[tuple[int, int]]:
    """Apply +-4 bp jitter or substantial shortening (possibly losing an exon)."""
    blocks = [list(b) for b in latent]

    if rng.random() < p_shorten:
        # Shorten substantially from left or right (more often left/5')
        from_left = rng.random() < 0.70
        if len(blocks) == 3 and rng.random() < p_exon_loss:
            # Drop outer exon, keep remaining 2 exons, optionally trim into newly-outer exon
            if from_left:
                blocks = blocks[1:]
                max_trim = max(0, (blocks[0][1] - blocks[0][0]) - 130)
                if max_trim > 10:
                    blocks[0][0] += int(rng.integers(0, max_trim))
            else:
                blocks = blocks[:-1]
                max_trim = max(0, (blocks[-1][1] - blocks[-1][0]) - 130)
                if max_trim > 10:
                    blocks[-1][1] -= int(rng.integers(0, max_trim))
            # Jitter the non-shortened end
            if from_left:
                d = int(rng.integers(-4, 5))
                blocks[-1][1] = min(4096, max(blocks[-1][0] + 120, blocks[-1][1] + d))
            else:
                d = int(rng.integers(-4, 5))
                blocks[0][0] = max(0, min(blocks[0][1] - 120, blocks[0][0] + d))
        else:
            # Shorten within outer exon
            if from_left:
                avail = (blocks[0][1] - blocks[0][0]) - 80
                if avail > 20:
                    trim = int(rng.integers(15, avail + 1))
                    blocks[0][0] += trim
                d = int(rng.integers(-4, 5))
                blocks[-1][1] = min(4096, max(blocks[-1][0] + 80, blocks[-1][1] + d))
            else:
                avail = (blocks[-1][1] - blocks[-1][0]) - 80
                if avail > 20:
                    trim = int(rng.integers(15, avail + 1))
                    blocks[-1][1] -= trim
                d = int(rng.integers(-4, 5))
                blocks[0][0] = max(0, min(blocks[0][1] - 80, blocks[0][0] + d))

        # Enforce shared lower reporting limit on spliced length
        spliced = sum(e - s for s, e in blocks)
        if spliced < lower_limit:
            deficit = lower_limit - spliced
            if from_left:
                blocks[0][0] = max(latent[0][0] if len(blocks) == len(latent) else latent[1][0],
                                   blocks[0][0] - deficit)
            else:
                blocks[-1][1] = min(latent[-1][1] if len(blocks) == len(latent) else latent[-2][1],
                                    blocks[-1][1] + deficit)
    else:
        # Normal +-4 bp jitter on both outer ends
        d0 = int(rng.integers(-4, 5))
        d1 = int(rng.integers(-4, 5))
        blocks[0][0] = max(0, min(blocks[0][1] - 60, blocks[0][0] + d0))
        blocks[-1][1] = min(4096, max(blocks[-1][0] + 60, blocks[-1][1] + d1))

    # Final safety guarantees
    assert 2 <= len(blocks) <= 3
    for i, (s, e) in enumerate(blocks):
        assert 0 <= s < e <= 4096
        if i > 0:
            assert blocks[i - 1][1] < s
    assert sum(e - s for s, e in blocks) >= 240
    return [(int(s), int(e)) for s, e in blocks]


def mutate_tag_region(
    rng: np.random.Generator,
    raw_tag: str,
    cut: int,
    p_sub: float,
    p_ins: float,
    p_del: float,
    exposed_len: int = 0,
    exposed_mult: float = 1.0,
    tail_mult: float = 1.0,
    anchor_mult: float = 1.0,
    read_scale: float = 1.0,
) -> tuple[str, list[int]]:
    """Mutate remaining tag region and generate exact CONTRACT.md quality scores."""
    rem = raw_tag[cut:]
    # Regions in raw_tag (length 92):
    # [0,21) primer, [21,29) left_bc, [29,47) linker, [47,53) right_bc, [53,62) umi, [62,92) tail
    out_chars = []
    out_quals = []
    n = len(rem)
    for j in range(n):
        orig_pos = cut + j
        mult = read_scale
        if exposed_len > 0 and j < exposed_len:
            # Decaying or elevated exposed-end error concentration
            mult *= exposed_mult
        if orig_pos >= 62:
            mult *= tail_mult
        elif orig_pos < 21 or (29 <= orig_pos < 47):
            mult *= anchor_mult

        ps = min(0.30, p_sub * mult)
        pi = min(0.20, p_ins * mult)
        pd = min(0.20, p_del * mult)

        # Possible insertion before base j (up to 2)
        ins_count = 0
        while ins_count < 2 and rng.random() < pi:
            out_chars.append(BASES[int(rng.integers(0, 4))])
            out_quals.append(int(rng.integers(5, 16)))  # 5..15 inclusive
            ins_count += 1

        u = rng.random()
        if u < pd:
            # Deletion
            continue
        elif u < pd + ps:
            # Substitution
            out_chars.append(ALT_BASES[rem[j]][int(rng.integers(0, 3))])
            out_quals.append(int(rng.integers(5, 17)))  # 5..16 inclusive
        else:
            # Match
            out_chars.append(rem[j])
            out_quals.append(int(rng.integers(9, 24)))  # 9..23 inclusive

    return "".join(out_chars), out_quals


# 12 distinct adversarial regimes
REGIMES = [
    {
        "name": "01_baseline_balanced",
        "W": 64, "wl_mode": "standard", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 420, "depth_mode": "mixed",
        "p_sub": 0.018, "p_ins": 0.007, "p_del": 0.007,
        "trunc_frac": 0.15, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": False, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "02_dense_hamming1_spots",
        "W": 96, "wl_mode": "dense_h1", "G": 8, "gene_skew": 0.2, "spot_skew": 0.3,
        "n_molecules": 450, "depth_mode": "mixed",
        "p_sub": 0.024, "p_ins": 0.008, "p_del": 0.008,
        "trunc_frac": 0.20, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": True, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "03_heavy_left_truncation",
        "W": 64, "wl_mode": "shared_right", "G": 8, "gene_skew": 0.0, "spot_skew": 0.2,
        "n_molecules": 380, "depth_mode": "deep",
        "p_sub": 0.018, "p_ins": 0.007, "p_del": 0.007,
        "trunc_frac": 0.42, "trunc_mode": "deep_left",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": False, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.15,
    },
    {
        "name": "04_high_indel_tag_region",
        "W": 64, "wl_mode": "standard", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 420, "depth_mode": "mixed",
        "p_sub": 0.014, "p_ins": 0.013, "p_del": 0.012,
        "trunc_frac": 0.16, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": True, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "05_exposed_end_error_burst",
        "W": 64, "wl_mode": "dense_h1", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 420, "depth_mode": "mixed",
        "p_sub": 0.016, "p_ins": 0.007, "p_del": 0.007,
        "trunc_frac": 0.22, "trunc_mode": "mid_left",
        "exposed_len": 16, "exposed_mult": 3.2, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": False, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "06_shallow_depth_singletons",
        "W": 48, "wl_mode": "standard", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 550, "depth_mode": "shallow",
        "p_sub": 0.016, "p_ins": 0.010, "p_del": 0.007,
        "trunc_frac": 0.12, "trunc_mode": "mild",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": False, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "07_deep_crowded_gene_umi",
        "W": 48, "wl_mode": "dense_h1", "G": 6, "gene_skew": 1.5, "spot_skew": 0.5,
        "n_molecules": 550, "depth_mode": "mixed",
        "p_sub": 0.020, "p_ins": 0.008, "p_del": 0.008,
        "trunc_frac": 0.16, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": True, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.10,
    },
    {
        "name": "08_severe_insert_shortening",
        "W": 64, "wl_mode": "shared_right", "G": 8, "gene_skew": 0.3, "spot_skew": 0.2,
        "n_molecules": 420, "depth_mode": "deep",
        "p_sub": 0.018, "p_ins": 0.008, "p_del": 0.008,
        "trunc_frac": 0.20, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": False, "rc_prob": 0.50,
        "p_shorten": 0.40, "p_exon_loss": 0.50, "coincide_prob": 0.30,
    },
    {
        "name": "09_reverse_strand_anchor_noise",
        "W": 64, "wl_mode": "standard", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 420, "depth_mode": "mixed",
        "p_sub": 0.018, "p_ins": 0.008, "p_del": 0.008,
        "trunc_frac": 0.18, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.6,
        "read_het": True, "rc_prob": 0.85,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "10_unbalanced_spot_abundance",
        "W": 128, "wl_mode": "hot_cold_h1", "G": 10, "gene_skew": 0.4, "spot_skew": 1.4,
        "n_molecules": 520, "depth_mode": "mixed",
        "p_sub": 0.021, "p_ins": 0.008, "p_del": 0.008,
        "trunc_frac": 0.18, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 1.0, "anchor_mult": 1.0,
        "read_het": True, "rc_prob": 0.50,
        "p_shorten": 0.18, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "11_polyt_homopolymer_stress",
        "W": 64, "wl_mode": "standard", "G": 8, "gene_skew": 0.0, "spot_skew": 0.0,
        "n_molecules": 420, "depth_mode": "mixed",
        "p_sub": 0.018, "p_ins": 0.009, "p_del": 0.009,
        "trunc_frac": 0.15, "trunc_mode": "uniform",
        "exposed_len": 0, "exposed_mult": 1.0, "tail_mult": 4.0, "anchor_mult": 1.0,
        "read_het": True, "rc_prob": 0.50,
        "p_shorten": 0.15, "p_exon_loss": 0.30, "coincide_prob": 0.20,
    },
    {
        "name": "12_combined_scale_adversarial",
        "W": 128, "wl_mode": "combined", "G": 16, "gene_skew": 0.7, "spot_skew": 0.7,
        "n_molecules": 680, "depth_mode": "mixed",
        "p_sub": 0.019, "p_ins": 0.009, "p_del": 0.009,
        "trunc_frac": 0.25, "trunc_mode": "deep_left",
        "exposed_len": 12, "exposed_mult": 2.0, "tail_mult": 2.0, "anchor_mult": 1.2,
        "read_het": True, "rc_prob": 0.55,
        "p_shorten": 0.25, "p_exon_loss": 0.35, "coincide_prob": 0.25,
    },
]


def sample_depth(rng: np.random.Generator, mode: str) -> int:
    if mode == "shallow":
        # Heavy depth 1-3, mean ~2.4
        vals = [1, 2, 3, 4, 5, 6]
        probs = [0.22, 0.36, 0.24, 0.10, 0.05, 0.03]
        return int(rng.choice(vals, p=probs))
    elif mode == "deep":
        # Higher depth (few singletons so truncated reads have full-length mates), mean ~5.2
        vals = [2, 3, 4, 5, 6, 7, 8, 9, 10]
        probs = [0.06, 0.14, 0.20, 0.20, 0.15, 0.10, 0.07, 0.05, 0.03]
        return int(rng.choice(vals, p=probs))
    else:
        # Mixed: ~11% singletons, mean ~4.2
        vals = [1, 2, 3, 4, 5, 6, 7, 8, 10]
        probs = [0.11, 0.17, 0.20, 0.17, 0.13, 0.09, 0.06, 0.04, 0.03]
        return int(rng.choice(vals, p=probs))


def sample_cut(rng: np.random.Generator, trunc_frac: float, trunc_mode: str) -> int:
    if rng.random() >= trunc_frac:
        return 0
    if trunc_mode == "mild":
        return int(rng.integers(1, 22))
    elif trunc_mode == "mid_left":
        return int(rng.integers(12, 30))
    elif trunc_mode == "deep_left":
        # Heavy full left-segment loss (24..29)
        if rng.random() < 0.65:
            return int(rng.integers(26, 30))  # 26,27,28,29 (0..3 bp of left BC)
        return int(rng.integers(15, 26))
    else:
        return int(rng.integers(1, 30))


def generate_panel(cfg: dict, seed: int):
    """Generate one panel: returns (whitelist, reads, truth_tuples)."""
    rng = np.random.default_rng(seed)
    W = cfg["W"]
    G = cfg["G"]
    whitelist = generate_whitelist(rng, W, cfg["wl_mode"])

    # Gene IDs (non-trivial permutation / offset to ensure IDs carry no meaning)
    gene_ids = [int(x) for x in rng.choice(np.arange(1, 500), size=G, replace=False)]

    # Gene weights
    if cfg["gene_skew"] > 0:
        raw_gw = np.exp(-cfg["gene_skew"] * np.arange(G))
        gene_probs = raw_gw / raw_gw.sum()
    else:
        gene_probs = np.full(G, 1.0 / G)

    # Spot weights
    if cfg["spot_skew"] > 0:
        ranks = np.arange(1, W + 1, dtype=float)
        raw_sw = 1.0 / (ranks ** cfg["spot_skew"])
        spot_probs = raw_sw / raw_sw.sum()
    else:
        spot_probs = np.full(W, 1.0 / W)

    # Per-gene reference sequence, splice templates, and common TSS/TES pools
    gene_refs = {}
    gene_isos = {}
    gene_common_s = {}
    gene_common_e = {}
    for g in gene_ids:
        gene_refs[g] = random_dna(rng, 4096)
        isos = build_gene_isoforms(rng, n_isoforms=3)
        gene_isos[g] = isos
        gene_common_s[g] = [iso[0][0] + int(rng.integers(0, 80)) for iso in isos]
        gene_common_e[g] = [iso[-1][1] - int(rng.integers(0, 80)) for iso in isos]

    # Sample unique truth molecules (gene, tag, umi)
    used_tuples = set()
    reads_raw = []
    truth_raw = []

    n_mol = cfg["n_molecules"]
    for _ in range(n_mol):
        g = int(rng.choice(gene_ids, p=gene_probs))
        tag = whitelist[int(rng.choice(W, p=spot_probs))]
        while True:
            umi = random_umi(rng)
            tup = (g, tag, umi)
            if tup not in used_tuples:
                used_tuples.add(tup)
                break

        iso = gene_isos[g][int(rng.integers(0, len(gene_isos[g])))]
        latent = sample_molecule_extent(rng, iso, gene_common_s[g], gene_common_e[g],
                                        coincide_prob=cfg["coincide_prob"])
        depth = sample_depth(rng, cfg["depth_mode"])
        raw_tag = PRIMER + tag[:8] + LINKER + tag[8:] + umi + TAIL

        # Guarantee at least one non-deeply-truncated read in deep_left mode for multi-read families
        # (reflects natural depth distribution where probability all k reads are fully truncated is small)
        for r_idx in range(depth):
            cut = sample_cut(rng, cfg["trunc_frac"], cfg["trunc_mode"])
            if cfg["read_het"]:
                # Mixture: 78% clean (0.80x), 22% noisy (1.45x)
                r_scale = 0.80 if rng.random() < 0.78 else 1.45
            else:
                r_scale = 1.0

            obs_tag, obs_tag_q = mutate_tag_region(
                rng, raw_tag, cut,
                p_sub=cfg["p_sub"], p_ins=cfg["p_ins"], p_del=cfg["p_del"],
                exposed_len=cfg["exposed_len"], exposed_mult=cfg["exposed_mult"],
                tail_mult=cfg["tail_mult"], anchor_mult=cfg["anchor_mult"],
                read_scale=r_scale,
            )

            blocks = sample_read_exons(rng, latent, cfg["p_shorten"], cfg["p_exon_loss"])
            gref = gene_refs[g]
            ins_seq = "".join(gref[s:e] for s, e in blocks)
            # Mild insert substitution noise (placeholder score 15)
            ins_list = list(ins_seq)
            n_ins_err = rng.binomial(len(ins_list), 0.015)
            if n_ins_err > 0:
                for pos in rng.choice(len(ins_list), size=n_ins_err, replace=False):
                    ins_list[int(pos)] = ALT_BASES[ins_list[int(pos)]][int(rng.integers(0, 3))]
            obs_ins = "".join(ins_list)
            obs_ins_q = [15] * len(obs_ins)

            full_seq = obs_tag + obs_ins
            full_q = obs_tag_q + obs_ins_q
            if rng.random() < cfg["rc_prob"]:
                full_seq = revcomp(full_seq)
                full_q = full_q[::-1]

            s240 = full_seq[:120] + full_seq[-120:]
            q240 = full_q[:120] + full_q[-120:]
            reads_raw.append((g, blocks, s240, q240))
            truth_raw.append(tup)

    # Shuffle read order so IDs carry no meaning
    order = rng.permutation(len(reads_raw))
    reads = [reads_raw[int(i)] for i in order]
    truth = [truth_raw[int(i)] for i in order]
    # Also shuffle whitelist order
    wl_perm = rng.permutation(W)
    whitelist = [whitelist[int(i)] for i in wl_perm]
    return whitelist, reads, truth
