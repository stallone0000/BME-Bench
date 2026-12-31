"""Independent hidden workload generator for spatial long-read tag/UMI reconstruction.

Strictly derived from CONTRACT.md. Pure deterministic generation using
SHA-256-seeded per-panel PRNGs.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, List, Optional, Set, Tuple

PRIMER = "TACACGACGCTCTTCCGATCT"
LINKER = "TCTTCAGCGTTCCCGAGA"
POLYT = "T" * 30
BASES = "ACGT"
NON_T = "ACG"
COMP = str.maketrans("ACGT", "TGCA")
REGIMES = ("wash", "burst", "crowd", "reload")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def _seed_rng(*parts) -> random.Random:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(b"bme239-roleb-v1|" + key).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices(BASES, k=n))


def _rand_umi(rng: random.Random) -> str:
    return "".join(rng.choices(BASES, k=7)) + "".join(rng.choices(NON_T, k=2))


def _mutate_umi_1bp(rng: random.Random, umi: str) -> str:
    pos = rng.randrange(9)
    alphabet = NON_T if pos >= 7 else BASES
    alts = [b for b in alphabet if b != umi[pos]]
    return umi[:pos] + rng.choice(alts) + umi[pos + 1:]


def _mutate_str_1bp(rng: random.Random, s: str, start: int = 0, end: Optional[int] = None) -> str:
    hi = len(s) if end is None else end
    pos = rng.randrange(start, hi)
    alts = [b for b in BASES if b != s[pos]]
    return s[:pos] + rng.choice(alts) + s[pos + 1:]


def _build_whitelist(rng: random.Random, n_tags: int, shared_right_frac: float = 0.45,
                     one_bp_left_frac: float = 0.25) -> List[str]:
    """Generate distinct 14-bp tags with shared-right-6mer groups and 1-bp left neighbors."""
    tags: List[str] = []
    seen: Set[str] = set()

    def add_tag(t: str) -> bool:
        if len(t) == 14 and t not in seen:
            seen.add(t)
            tags.append(t)
            return True
        return False

    # Seed initial distinct random tags
    base_count = max(2, int(round(n_tags * (1.0 - shared_right_frac))))
    while len(tags) < min(base_count, n_tags):
        add_tag(_rand_dna(rng, 14))

    # Add shared-right-segment tags (some differing by only 1 left base, some by multiple left bases)
    attempts = 0
    while len(tags) < n_tags and attempts < n_tags * 30:
        attempts += 1
        anchor = rng.choice(tags)
        right = anchor[8:]
        if rng.random() < one_bp_left_frac / max(0.05, shared_right_frac):
            left = _mutate_str_1bp(rng, anchor[:8])
        else:
            left = _rand_dna(rng, 8)
        add_tag(left + right)

    while len(tags) < n_tags:
        add_tag(_rand_dna(rng, 14))

    rng.shuffle(tags)
    return tags


def _build_gene_isoforms(rng: random.Random, n_isoforms: int, crowd_mode: bool) -> List[Tuple[Tuple[int, int], ...]]:
    """Build 2-3 exon isoforms within [0, 4096] with shared terminal exons and alternative 3' ends.

    Guarantees:
    - Terminal exon length >= 260 bp (so fragment start in [25, 210] upstream stays inside terminal exon).
    - Every isoform (and every 3-exon isoform after dropping exon 1) has spliced length >= 260 bp
      so total read length after up to 29-bp clipping is always >= 240 bp (windows never overlap).
    """
    isoforms: List[Tuple[Tuple[int, int], ...]] = []

    # Define 2 shared terminal exon starts (one primary, one secondary)
    # Primary terminal exon starts around 1800..2400; allow alternative 3' ends up to ~3950
    t1_start = rng.randint(1750, 2250)
    t2_start = rng.randint(2350, 2750)

    # Upstream exon templates (exon1, exon2)
    e1_variants = [
        (rng.randint(40, 140), rng.randint(260, 420)),
        (rng.randint(150, 260), rng.randint(440, 620)),
    ]
    e2_variants = [
        (rng.randint(760, 920), rng.randint(1080, 1260)),
        (rng.randint(980, 1140), rng.randint(1320, 1520)),
    ]

    # Alternative 3' ends in primary terminal exon (enriched for nearby alternative 3' ends)
    base_e3 = t1_start + rng.randint(320, 460)
    if crowd_mode:
        offsets = [0, rng.randint(42, 72), rng.randint(100, 145), rng.randint(175, 250)]
    else:
        offsets = [0, rng.randint(75, 120), rng.randint(165, 235), rng.randint(275, 390)]

    # Build primary terminal-exon family (shared terminal exon, alternative 3' ends)
    for k, off in enumerate(offsets):
        e3 = min(4040, base_e3 + off)
        e1 = e1_variants[k % len(e1_variants)]
        e2 = e2_variants[(k // 2) % len(e2_variants)]
        if k % 3 == 0:
            blocks = (e1, (t1_start, e3))
        else:
            blocks = (e1, e2, (t1_start, e3))
        isoforms.append(blocks)

    # Additional isoforms (secondary terminal exon or alternative upstream junctions)
    while len(isoforms) < n_isoforms:
        if rng.random() < 0.55:
            ts = t2_start
            e3 = min(4040, ts + rng.randint(310, 720))
        else:
            ts = t1_start
            e3 = min(4040, base_e3 + rng.randint(50, 450))
        e1 = e1_variants[rng.randrange(len(e1_variants))]
        e2 = e2_variants[rng.randrange(len(e2_variants))]
        if rng.random() < 0.45:
            blocks = (e1, (ts, e3))
        else:
            blocks = (e1, e2, (ts, e3))
        if blocks not in isoforms:
            isoforms.append(blocks)

    return isoforms[:n_isoforms]


def _realize_blocks(rng: random.Random, isoform: Tuple[Tuple[int, int], ...],
                    p_short5: float) -> List[Tuple[int, int]]:
    """Apply optional 5' shortening (including exon-1 loss on 3-exon transcripts) and +/-4 outer jitter."""
    blks = list(isoform)
    if rng.random() < p_short5:
        if len(blks) == 3 and rng.random() < 0.35:
            # Drop first exon completely; surviving splice junction (e2_end -> e3_start) unchanged
            blks = blks[1:]
        else:
            s0, e0 = blks[0]
            max_trim = max(0, (e0 - s0) - 50)
            if max_trim > 8:
                trim = rng.randint(8, max_trim)
                blks[0] = (s0 + trim, e0)

    # Independent outer coordinate jitter in [-4, 4]
    s0, e0 = blks[0]
    j5 = rng.randint(-4, 4)
    ns0 = max(0, min(e0 - 25, s0 + j5))
    blks[0] = (ns0, e0)

    sl, el = blks[-1]
    j3 = rng.randint(-4, 4)
    nel = min(4096, max(sl + 240, el + j3))
    blks[-1] = (sl, nel)

    return blks


def _corrupt_cassette(
    rng: random.Random,
    tag: str,
    umi: str,
    clip: int,
    p_sub: float,
    p_ins: float,
    p_del: float,
    p_pcr_umi: float,
    exposed_mult: float = 1.6,
    polyt_mult: float = 1.8,
) -> Tuple[str, List[int]]:
    """Simulate pre-sequencing PCR UMI error, prefix clipping, and cassette sequencing noise.

    Exact quality rules from CONTRACT.md:
      - Correct cassette base: UniformInt(9, 23)
      - Inserted cassette base: UniformInt(5, 15)
      - Substituted cassette base: UniformInt(5, 16)
    """
    copy_umi = _mutate_umi_1bp(rng, umi) if rng.random() < p_pcr_umi else umi
    clean = PRIMER + tag[:8] + LINKER + tag[8:] + copy_umi + POLYT  # length 92
    clip = max(0, min(29, clip))
    surviving = clean[clip:]
    polyt_start_idx = max(0, 62 - clip)

    out_seq: List[str] = []
    out_q: List[int] = []
    n_surv = len(surviving)
    for idx, ch in enumerate(surviving):
        mult = 1.0
        if idx < 10:
            mult *= exposed_mult
        if idx >= polyt_start_idx:
            mult *= polyt_mult

        ps = min(0.35, p_sub * mult)
        pi = min(0.20, p_ins * mult)
        pd = min(0.20, p_del * mult)

        # Optional insertion before base
        if rng.random() < pi:
            out_seq.append(rng.choice(BASES))
            out_q.append(rng.randint(5, 15))

        r = rng.random()
        if r < pd:
            # Deletion
            continue
        elif r < pd + ps:
            # Substitution
            alts = [b for b in BASES if b != ch]
            out_seq.append(rng.choice(alts))
            out_q.append(rng.randint(5, 16))
        else:
            # Match
            out_seq.append(ch)
            out_q.append(rng.randint(9, 23))

    return "".join(out_seq), out_q


def _make_read(
    rng: random.Random,
    gene_id: int,
    gene_ref: str,
    cassette_tag: str,
    cassette_umi: str,
    insert_isoform: Tuple[Tuple[int, int], ...],
    clip: int,
    p_sub: float,
    p_ins: float,
    p_del: float,
    p_pcr_umi: float,
    p_short5: float,
) -> Tuple[int, List[Tuple[int, int]], str, List[int]]:
    blocks = _realize_blocks(rng, insert_isoform, p_short5)
    spliced_ref = "".join(gene_ref[s:e] for s, e in blocks)
    insert_seq = revcomp(spliced_ref)
    insert_q = [15] * len(insert_seq)

    c_seq, c_q = _corrupt_cassette(
        rng, cassette_tag, cassette_umi, clip, p_sub, p_ins, p_del, p_pcr_umi
    )
    full_seq = c_seq + insert_seq
    full_q = c_q + insert_q
    assert len(full_seq) >= 240 and len(full_seq) == len(full_q)

    if rng.random() < 0.5:
        full_seq = revcomp(full_seq)
        full_q = full_q[::-1]

    seq_win = full_seq[:120] + full_seq[-120:]
    q_win = full_q[:120] + full_q[-120:]
    return (gene_id, blocks, seq_win, q_win)


def _sample_frag_start(
    rng: random.Random,
    isoform: Tuple[Tuple[int, int], ...],
    mu_g: float,
    sigma_frag: float,
    p_outlier: float,
) -> int:
    term_start, latent_e3 = isoform[-1]
    max_dist = min(210, latent_e3 - term_start)
    min_dist = 25
    if rng.random() < p_outlier:
        dist = rng.randint(min_dist, max_dist)
    else:
        dist = int(round(rng.gauss(mu_g, sigma_frag)))
        dist = max(min_dist, min(max_dist, dist))
    start = latent_e3 - dist
    assert 0 <= start < 4096 and term_start <= start < latent_e3
    return start


def _regime_config(regime: str, is_additional: bool, panel_idx: int) -> dict:
    """Return physical parameters for a given regime and optional library preparation condition."""
    cond = (panel_idx % 3) if is_additional else -1

    if regime == "wash":
        cfg = {
            "n_tags": 32,
            "shared_right_frac": 0.62,
            "one_bp_left_frac": 0.36,
            "n_genes": 5,
            "mols_per_gene": (20, 28),
            "crowd_mode": False,
            "skew_alpha": 0.85,
            "neighbor_umi_rate": 0.14,
            "p_capture": 0.90,
            "p_sr_umi_err": 0.06,
            "unmatched_mult": 0.45,
            "sigma_frag": 11.5,
            "p_frag_outlier": 0.03,
            "p_pcr_umi": 0.009,
            "p_short5": 0.25,
            "coincident_recomb_prob": 0.022,
            "nearby_recomb_prob": 0.68,
            # Progressive prefix clipping across 4 batches (up to full 29-bp left-BC loss)
            "batch_clip": [(0, 6), (5, 16), (11, 25), (18, 29)],
            "batch_sub": [0.0050, 0.0060, 0.0068, 0.0075],
            "batch_ins": [0.0016, 0.0020, 0.0023, 0.0025],
            "batch_del": [0.0016, 0.0020, 0.0023, 0.0025],
            "batch_recomb": [0.13, 0.16, 0.18, 0.15],
        }
    elif regime == "burst":
        cfg = {
            "n_tags": 32,
            "shared_right_frac": 0.48,
            "one_bp_left_frac": 0.28,
            "n_genes": 5,
            "mols_per_gene": (20, 27),
            "crowd_mode": False,
            "skew_alpha": 0.80,
            "neighbor_umi_rate": 0.15,
            "p_capture": 0.89,
            "p_sr_umi_err": 0.07,
            "unmatched_mult": 0.55,
            "sigma_frag": 12.0,
            "p_frag_outlier": 0.035,
            "p_pcr_umi": 0.012,
            "p_short5": 0.25,
            "coincident_recomb_prob": 0.025,
            "nearby_recomb_prob": 0.66,
            # High base error (bursty)
            "batch_clip": [(0, 8), (0, 11), (2, 13), (0, 9)],
            "batch_sub": [0.013, 0.019, 0.017, 0.012],
            "batch_ins": [0.0038, 0.0052, 0.0048, 0.0035],
            "batch_del": [0.0038, 0.0052, 0.0048, 0.0035],
            "batch_recomb": [0.14, 0.18, 0.17, 0.14],
        }
    elif regime == "crowd":
        cfg = {
            "n_tags": 28,
            "shared_right_frac": 0.52,
            "one_bp_left_frac": 0.30,
            "n_genes": 4,
            "mols_per_gene": (26, 36),
            "crowd_mode": True,
            "skew_alpha": 0.45,  # Strong concentration into few spots
            "neighbor_umi_rate": 0.24,
            "p_capture": 0.82,  # Reduced fragment coverage
            "p_sr_umi_err": 0.08,
            "unmatched_mult": 0.60,
            "sigma_frag": 13.5,
            "p_frag_outlier": 0.045,
            "p_pcr_umi": 0.013,
            "p_short5": 0.28,
            "coincident_recomb_prob": 0.055,
            "nearby_recomb_prob": 0.70,
            "batch_clip": [(0, 8), (2, 13), (2, 14), (0, 10)],
            "batch_sub": [0.007, 0.0095, 0.0095, 0.008],
            "batch_ins": [0.0024, 0.0030, 0.0032, 0.0026],
            "batch_del": [0.0024, 0.0030, 0.0032, 0.0026],
            "batch_recomb": [0.18, 0.23, 0.22, 0.18],
        }
    elif regime == "reload":
        cfg = {
            "n_tags": 36,
            "shared_right_frac": 0.52,
            "one_bp_left_frac": 0.28,
            "n_genes": 5,
            "mols_per_gene": (20, 27),
            "crowd_mode": False,
            "skew_alpha": 0.75,
            "neighbor_umi_rate": 0.15,
            "p_capture": 0.89,
            "p_sr_umi_err": 0.07,
            "unmatched_mult": 2.6,  # Large unmatched fragment pool
            "sigma_frag": 12.0,
            "p_frag_outlier": 0.035,
            "p_pcr_umi": 0.011,
            "p_short5": 0.25,
            "coincident_recomb_prob": 0.028,
            "nearby_recomb_prob": 0.65,
            # Abrupt degradation in batch 1 & 2, abrupt clean recovery in batch 3
            "batch_clip": [(0, 5), (12, 29), (6, 20), (0, 4)],
            "batch_sub": [0.0055, 0.019, 0.011, 0.0045],
            "batch_ins": [0.0020, 0.0058, 0.0036, 0.0016],
            "batch_del": [0.0020, 0.0058, 0.0036, 0.0016],
            "batch_recomb": [0.12, 0.27, 0.18, 0.09],
        }
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Additional 19 panels cycle 3 library preparation conditions:
    # cond 0: broader fragment start dispersion + outliers
    # cond 1: lower short-read capture + more short-read UMI errors
    # cond 2: sharper expression skew + denser 1-bp UMI crowding
    if cond == 0:
        cfg["sigma_frag"] = cfg["sigma_frag"] * 1.45
        cfg["p_frag_outlier"] = min(0.11, cfg["p_frag_outlier"] + 0.035)
    elif cond == 1:
        cfg["p_capture"] = max(0.70, cfg["p_capture"] - 0.07)
        cfg["p_sr_umi_err"] = min(0.16, cfg["p_sr_umi_err"] + 0.05)
    elif cond == 2:
        cfg["skew_alpha"] = max(0.32, cfg["skew_alpha"] * 0.68)
        cfg["neighbor_umi_rate"] = min(0.38, cfg["neighbor_umi_rate"] + 0.09)
        cfg["p_pcr_umi"] = min(0.025, cfg["p_pcr_umi"] + 0.003)

    return cfg


def generate_panel(regime: str, panel_idx: int, is_additional: bool = False) -> dict:
    """Generate one complete 4-batch scored panel and its exact ground truth."""
    rng = _seed_rng("panel", regime, "add" if is_additional else "pri", panel_idx)
    cfg = _regime_config(regime, is_additional, panel_idx)

    whitelist = _build_whitelist(
        rng, cfg["n_tags"], cfg["shared_right_frac"], cfg["one_bp_left_frac"]
    )
    n_genes = cfg["n_genes"]
    # Use deterministic non-trivial gene IDs (mix of sequential and occasional offset/noncontiguous)
    gene_base = rng.choice([0, 10, 100])
    gene_ids = [gene_base + g * rng.choice([1, 2]) for g in range(n_genes)]
    # Ensure distinct gene IDs
    gene_ids = list(dict.fromkeys(gene_ids))
    while len(gene_ids) < n_genes:
        gene_ids.append(max(gene_ids) + 3)

    short_reads: Dict[int, Tuple[Tuple[str, str, int], ...]] = {}
    fragment_starts: Dict[int, Dict[Tuple[str, str], int]] = {}
    batch_events: List[List[Tuple[tuple, bool, Optional[Tuple[int, str, str]]]]] = [
        [] for _ in range(4)
    ]

    for g_id in gene_ids:
        gene_ref = _rand_dna(rng, 4096)
        n_iso = rng.randint(5, 7)
        isoforms = _build_gene_isoforms(rng, n_iso, cfg["crowd_mode"])
        mu_g = float(rng.randint(65, 160))

        # Skewed spatial tag weights for this gene (Gamma / power-law)
        raw_w = [rng.gammavariate(cfg["skew_alpha"], 1.0) for _ in whitelist]
        # Boost 2-4 hotspots so gene spatial abundance is realistically skewed
        n_hot = rng.randint(2, min(5, len(whitelist)))
        for h_idx in rng.sample(range(len(whitelist)), n_hot):
            raw_w[h_idx] *= rng.uniform(3.0, 7.0)
        tot_w = sum(raw_w)
        tag_weights = [w / tot_w for w in raw_w]

        # Isoform expression weights
        iso_w = [rng.gammavariate(1.2, 1.0) for _ in isoforms]

        n_mols = rng.randint(cfg["mols_per_gene"][0], cfg["mols_per_gene"][1])
        mols = []  # list of dicts: tag, umi, isoform, batches_copies
        used_keys: Set[Tuple[str, str]] = set()
        umis_by_tag: Dict[str, List[str]] = {}

        for _ in range(n_mols):
            tag = rng.choices(whitelist, weights=tag_weights, k=1)[0]
            existing_umis = umis_by_tag.get(tag, [])
            umi = None
            if existing_umis and rng.random() < cfg["neighbor_umi_rate"]:
                for _try in range(10):
                    cand = _mutate_umi_1bp(rng, rng.choice(existing_umis))
                    if (tag, cand) not in used_keys:
                        umi = cand
                        break
            if umi is None:
                for _try in range(30):
                    cand = _rand_umi(rng)
                    if (tag, cand) not in used_keys:
                        umi = cand
                        break
            if umi is None:
                continue
            used_keys.add((tag, umi))
            umis_by_tag.setdefault(tag, []).append(umi)
            iso = rng.choices(isoforms, weights=iso_w, k=1)[0]

            # Choose long-read copy counts across the 4 batches (at least 1 copy total!)
            # Distribution: mix of singletons, 2-4 copies, and deeper families (up to ~8 copies),
            # spread across 1 to 4 batches with possible intervening gaps.
            r_depth = rng.random()
            if r_depth < 0.14:
                total_copies = 1
            elif r_depth < 0.48:
                total_copies = rng.randint(2, 3)
            elif r_depth < 0.82:
                total_copies = rng.randint(4, 5)
            else:
                total_copies = rng.randint(6, 8)

            # Pick which batches receive copies (allow gaps like [0, 3])
            n_active_b = min(total_copies, rng.choices([1, 2, 3, 4], weights=[0.25, 0.35, 0.25, 0.15])[0])
            active_batches = sorted(rng.sample(range(4), n_active_b))
            counts = [0, 0, 0, 0]
            for b in active_batches:
                counts[b] = 1
            for _extra in range(total_copies - n_active_b):
                counts[rng.choice(active_batches)] += 1

            mols.append({
                "tag": tag,
                "umi": umi,
                "iso": iso,
                "counts": counts,
            })

        # Short-read aliquot for this gene
        sr_map: Dict[Tuple[str, str], int] = {}
        fs_map: Dict[Tuple[str, str], int] = {}

        for m in mols:
            if rng.random() < cfg["p_capture"]:
                k = (m["tag"], m["umi"])
                # Fragment count has no fixed relation to long-read depth
                sr_cnt = max(1, int(round(math.exp(rng.gauss(1.9, 0.85)))))
                sr_map[k] = sr_cnt
                f_start = _sample_frag_start(rng, m["iso"], mu_g, cfg["sigma_frag"], cfg["p_frag_outlier"])
                fs_map[k] = f_start

                # Optional low-count 1-bp UMI error in short reads inheriting source's start
                if rng.random() < cfg["p_sr_umi_err"]:
                    err_u = _mutate_umi_1bp(rng, m["umi"])
                    ek = (m["tag"], err_u)
                    if ek not in sr_map and ek not in used_keys:
                        sr_map[ek] = rng.randint(1, 3)
                        fs_map[ek] = f_start

        # Unmatched short-read molecules (absent from long reads)
        n_unmatched = int(round(len(mols) * cfg["unmatched_mult"]))
        for _ in range(n_unmatched):
            tag = rng.choices(whitelist, weights=tag_weights, k=1)[0]
            umi = _rand_umi(rng)
            k = (tag, umi)
            if k in sr_map or k in used_keys:
                continue
            iso = rng.choices(isoforms, weights=iso_w, k=1)[0]
            sr_map[k] = max(1, int(round(math.exp(rng.gauss(1.5, 0.8)))))
            fs_map[k] = _sample_frag_start(rng, iso, mu_g, cfg["sigma_frag"], cfg["p_frag_outlier"])

        sr_records = [(tag, umi, cnt) for (tag, umi), cnt in sr_map.items()]
        rng.shuffle(sr_records)
        short_reads[g_id] = tuple(sr_records)
        fragment_starts[g_id] = fs_map

        # Realize authentic long reads per batch
        for b in range(4):
            c_lo, c_hi = cfg["batch_clip"][b]
            p_sub = cfg["batch_sub"][b]
            p_ins = cfg["batch_ins"][b]
            p_del = cfg["batch_del"][b]

            batch_auth_count = 0
            for m in mols:
                for _copy in range(m["counts"][b]):
                    clip = rng.randint(c_lo, c_hi)
                    # Mild per-read noise variability (especially bursty in burst regime)
                    read_mult = rng.uniform(0.7, 1.45) if regime == "burst" else rng.uniform(0.8, 1.25)
                    rd = _make_read(
                        rng, g_id, gene_ref, m["tag"], m["umi"], m["iso"],
                        clip, p_sub * read_mult, p_ins * read_mult, p_del * read_mult,
                        cfg["p_pcr_umi"], cfg["p_short5"],
                    )
                    batch_events[b].append((rd, True, (g_id, m["tag"], m["umi"])))
                    batch_auth_count += 1

            # Realize recombinants for this gene in this batch
            if len(mols) >= 2 and batch_auth_count > 0:
                p_rec = cfg["batch_recomb"][b]
                expected_rec = batch_auth_count * p_rec / max(0.1, 1.0 - p_rec)
                n_rec = int(expected_rec) + (1 if rng.random() < (expected_rec - int(expected_rec)) else 0)
                if b == 0 and n_rec == 0:
                    n_rec = 1  # Ensure C > 0 even in sparse panels

                # Pre-group molecules by terminal exon start for nearby-3'-end enrichment
                by_term: Dict[int, List[int]] = {}
                for idx_m, m in enumerate(mols):
                    by_term.setdefault(m["iso"][-1][0], []).append(idx_m)

                for _r in range(n_rec):
                    idx_a = rng.randrange(len(mols))
                    mol_a = mols[idx_a]
                    term_a = mol_a["iso"][-1][0]
                    e3_a = mol_a["iso"][-1][1]

                    same_term_diff_e3 = [
                        j for j in by_term.get(term_a, [])
                        if j != idx_a and abs(mols[j]["iso"][-1][1] - e3_a) >= 25
                    ]
                    diff_extent = [
                        j for j in range(len(mols))
                        if j != idx_a and mols[j]["iso"] != mol_a["iso"]
                    ]
                    same_extent = [
                        j for j in range(len(mols))
                        if j != idx_a and mols[j]["iso"] == mol_a["iso"]
                    ]

                    r_pair = rng.random()
                    if r_pair < cfg["coincident_recomb_prob"] and same_extent:
                        idx_b = rng.choice(same_extent)
                    elif r_pair < cfg["coincident_recomb_prob"] + cfg["nearby_recomb_prob"] and same_term_diff_e3:
                        idx_b = rng.choice(same_term_diff_e3)
                    elif diff_extent:
                        idx_b = rng.choice(diff_extent)
                    else:
                        others = [j for j in range(len(mols)) if j != idx_a]
                        idx_b = rng.choice(others)

                    mol_b = mols[idx_b]
                    clip = rng.randint(c_lo, c_hi)
                    read_mult = rng.uniform(0.7, 1.45) if regime == "burst" else rng.uniform(0.8, 1.25)
                    rd = _make_read(
                        rng, g_id, gene_ref, mol_a["tag"], mol_a["umi"], mol_b["iso"],
                        clip, p_sub * read_mult, p_ins * read_mult, p_del * read_mult,
                        cfg["p_pcr_umi"], cfg["p_short5"],
                    )
                    batch_events[b].append((rd, False, None))

    # Shuffle within each batch and assign continuous global read_ids
    batches: List[List[Tuple[int, List[Tuple[int, int]], str, List[int]]]] = []
    authentic_reads: Dict[int, Tuple[int, str, str]] = {}
    recombinant_reads: Set[int] = set()
    read_meta: List[Tuple[int, int, int]] = []  # (gene, num_exons, span)
    true_families: Dict[Tuple[int, str, str], List[int]] = {}

    read_id = 0
    for b in range(4):
        events = batch_events[b]
        rng.shuffle(events)
        b_reads = []
        for rd, is_auth, key in events:
            gene_id, blocks, seq, q = rd
            span = blocks[-1][1] - blocks[0][0]
            read_meta.append((gene_id, len(blocks), span))
            if is_auth:
                assert key is not None
                authentic_reads[read_id] = key
                true_families.setdefault(key, []).append(read_id)
            else:
                recombinant_reads.add(read_id)
            b_reads.append(rd)
            read_id += 1
        batches.append(b_reads)

    # Exact representative ranking: greatest num_exons, then greatest span, then smallest read_id
    true_reps: Dict[Tuple[int, str, str], int] = {}
    for key, rids in true_families.items():
        best_rid = max(rids, key=lambda r: (read_meta[r][1], read_meta[r][2], -r))
        true_reps[key] = best_rid

    assert len(authentic_reads) > 0 and len(recombinant_reads) > 0 and len(true_families) > 0
    assert 1 <= len(whitelist) <= 128
    assert 1 <= len(gene_ids) <= 16
    assert 1 <= read_id <= 12000
    assert sum(len(v) for v in short_reads.values()) <= 12000

    return {
        "regime": regime,
        "panel_idx": panel_idx,
        "is_additional": is_additional,
        "whitelist": whitelist,
        "short_reads": short_reads,
        "fragment_starts": fragment_starts,
        "batches": batches,
        "truth": {
            "authentic_reads": authentic_reads,
            "recombinant_reads": recombinant_reads,
            "read_meta": read_meta,
            "true_families": true_families,
            "true_reps": true_reps,
        },
    }


def build_structural_probes() -> List[dict]:
    """Build structural, boundary, malformed-input, max-scale, and determinism probes."""
    probes = []

    # 1. Single read, single tag, empty fragment table, fragment_starts=None
    rng = _seed_rng("probe", "single_read")
    tag = "ATCCTAGTGGTACA"
    umi = "ACATTAGGC"
    ins = _rand_dna(rng, 240)
    seq = PRIMER + tag[:8] + LINKER + tag[8:] + umi + POLYT + ins
    probes.append({
        "name": "single_read_minimal",
        "whitelist": [tag],
        "short_reads": {},
        "fragment_starts": None,
        "batches": [[(0, [(10, 130), (350, 560)], seq[:120] + seq[-120:], [18] * 240)]],
    })

    # 2. Close tags (1-bp left difference & shared right), mixed orientation, empty middle batch
    rng = _seed_rng("probe", "close_tags_mixed")
    t1 = "GCTAGCTA" + "ACGTTC"
    t2 = "TCTAGCTA" + "ACGTTC"  # 1-bp left diff, identical right
    t3 = "AACCGGTT" + "ACGTTC"  # shared right
    u1, u2 = "CGTACGACG", "CGTACGACC"
    ref = _rand_dna(rng, 4096)
    iso1 = ((100, 320), (1400, 1850))
    iso2 = ((100, 320), (700, 950), (1400, 1950))
    r0 = _make_read(rng, 7, ref, t1, u1, iso1, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    r1 = _make_read(rng, 7, ref, t2, u2, iso2, 6, 0.01, 0.0, 0.0, 0.0, 0.2)
    r2 = _make_read(rng, 7, ref, t3, u1, iso1, 12, 0.02, 0.01, 0.01, 0.0, 0.0)
    probes.append({
        "name": "close_tags_mixed_orientation_empty_batch",
        "whitelist": [t1, t2, t3],
        "short_reads": {7: ((t1, u1, 5), (t2, u2, 3))},
        "fragment_starts": {7: {(t1, u1): 1740, (t2, u2): 1830}},
        "batches": [[r0], [], [r1, r2], []],
    })

    # 3. Negative and noncontiguous gene IDs, missing genes in short reads and batches
    rng = _seed_rng("probe", "arbitrary_genes")
    wl = _build_whitelist(rng, 8)
    ref = _rand_dna(rng, 4096)
    iso = ((50, 280), (1200, 1650))
    b0 = [_make_read(rng, -42, ref, wl[0], _rand_umi(rng), iso, 0, 0.01, 0.0, 0.0, 0.0, 0.0)]
    b1 = [_make_read(rng, 1000003, ref, wl[1], _rand_umi(rng), iso, 5, 0.01, 0.0, 0.0, 0.0, 0.0)]
    b2 = [_make_read(rng, -7, ref, wl[2], _rand_umi(rng), iso, 2, 0.01, 0.0, 0.0, 0.0, 0.0)]
    probes.append({
        "name": "arbitrary_negative_and_missing_genes",
        "whitelist": wl,
        "short_reads": {
            -42: ((wl[0], "AACCTTGCG", 4),),
            999999: ((wl[3], "GGTTAACCA", 7),),  # gene absent from long reads
        },
        "fragment_starts": None,  # structural check omitting fragment_starts
        "batches": [b0, b1, b2],
    })

    # 4. Maximum whitelist size (128 distinct tags), 4 batches
    rng = _seed_rng("probe", "max_128_tags")
    wl128 = _build_whitelist(rng, 128, shared_right_frac=0.5, one_bp_left_frac=0.25)
    ref = _rand_dna(rng, 4096)
    iso_a = ((80, 300), (1500, 1960))
    iso_b = ((80, 300), (750, 1020), (1500, 2080))
    batches128 = [[] for _ in range(4)]
    sr128 = []
    fs128 = {}
    for k in range(24):
        tg = wl128[k * 5 % 128]
        um = _rand_umi(rng)
        iso = iso_a if k % 2 == 0 else iso_b
        sr128.append((tg, um, rng.randint(1, 20)))
        fs128[(tg, um)] = iso[-1][1] - rng.randint(60, 140)
        for b in range(4):
            if (k + b) % 2 == 0:
                batches128[b].append(
                    _make_read(rng, 101, ref, tg, um, iso, b * 6, 0.015, 0.005, 0.005, 0.0, 0.2)
                )
    probes.append({
        "name": "max_whitelist_128_tags",
        "whitelist": wl128,
        "short_reads": {101: tuple(sr128)},
        "fragment_starts": {101: fs128},
        "batches": batches128,
    })

    # 5. Fully corrupted 240-bp window pairs (arbitrary bases & qualities in [5, 23])
    rng = _seed_rng("probe", "corrupted_windows")
    wl_c = _build_whitelist(rng, 6)
    bad_reads = []
    for i in range(12):
        seq_bad = _rand_dna(rng, 240)
        q_bad = [rng.randint(5, 23) for _ in range(240)]
        bad_reads.append((3, [(20, 220), (900, 1250)], seq_bad, q_bad))
    probes.append({
        "name": "fully_corrupted_windows",
        "whitelist": wl_c,
        "short_reads": {},
        "fragment_starts": {},
        "batches": [bad_reads[:6], bad_reads[6:]],
    })

    return probes
