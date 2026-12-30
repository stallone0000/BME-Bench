"""Hidden spatial long-read workload generator and scorer strictly following CONTRACT.md."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

PRIMER = "TACACGACGCTCTTCCGATCT"  # 21 bp
LINKER = "TCTTCAGCGTTCCCGAGA"     # 18 bp
LEFT_LEN = 8
RIGHT_LEN = 6
TAG_LEN = 14
UMI_LEN = 9
TAIL_LEN = 30
TAIL = "T" * TAIL_LEN

BASES = np.array(list("ACGT"))
NON_T_BASES = np.array(list("ACG"))
RC_TRANS = str.maketrans("ACGT", "TGCA")

LIMITS: Dict[str, Dict[str, float]] = {
    "wash":    {"spatial": 0.05046, "identity": 0.08301, "family": 0.08329, "phantom": 0.22353, "lost_rep": 0.10617},
    "burst":   {"spatial": 0.08036, "identity": 0.12468, "family": 0.13567, "phantom": 0.34844, "lost_rep": 0.14933},
    "dropout": {"spatial": 0.06633, "identity": 0.12059, "family": 0.12134, "phantom": 0.34519, "lost_rep": 0.15293},
    "crowd":   {"spatial": 0.06300, "identity": 0.11035, "family": 0.11701, "phantom": 0.29861, "lost_rep": 0.13407},
    "short":   {"spatial": 0.06789, "identity": 0.11492, "family": 0.12123, "phantom": 0.33040, "lost_rep": 0.14105},
    "reload":  {"spatial": 0.07217, "identity": 0.11228, "family": 0.12504, "phantom": 0.30998, "lost_rep": 0.13675},
    "pooled":  {"spatial": 0.06661, "identity": 0.11103, "family": 0.11726, "phantom": 0.30936, "lost_rep": 0.13628},
}

REGIME_ORDER = ["wash", "burst", "dropout", "crowd", "short", "reload"]
METRIC_ORDER = ["spatial", "identity", "family", "phantom", "lost_rep"]

# Six distinct adversarial biological/sequencing regimes matching CONTRACT.md
REGIME_CONFIGS = {
    "wash": {
        "n_tags": 64,
        "group_size": 7,
        "close_left_prob": 0.78,
        "n_genes": 10,
        "n_mols": 560,
        "depth_mean": 3.5,
        "sr_capture": 0.74,
        "sr_unmatched_ratio": 0.85,
        "sr_err_rate": 0.09,
        "spatial_alpha": 0.30,
        "clip_profiles": [
            # Progressive left-side loss across batches 0 -> 1 -> 2 -> 3
            (0.02, 0.06, 0.35),
            (0.20, 0.18, 0.28),
            (0.48, 0.22, 0.15),
            (0.76, 0.14, 0.05),
        ],
        "sub_rate": 0.0086,
        "ins_rate": 0.0028,
        "del_rate": 0.0030,
        "end_mult": 1.65,
        "tail_mult": 1.85,
        "shorten_prob": 0.20,
        "exon_loss_prob": 0.08,
        "close_umi_prob": 0.08,
    },
    "burst": {
        "n_tags": 64,
        "group_size": 8,
        "close_left_prob": 0.78,
        "n_genes": 10,
        "n_mols": 540,
        "depth_mean": 3.5,
        "sr_capture": 0.74,
        "sr_unmatched_ratio": 0.85,
        "sr_err_rate": 0.10,
        "spatial_alpha": 0.34,
        "clip_profiles": [
            (0.28, 0.18, 0.24),
            (0.40, 0.18, 0.20),
            (0.38, 0.18, 0.20),
            (0.46, 0.18, 0.16),
        ],
        "sub_rate": 0.0135,
        "ins_rate": 0.0043,
        "del_rate": 0.0047,
        "end_mult": 1.90,
        "tail_mult": 2.30,
        "shorten_prob": 0.20,
        "exon_loss_prob": 0.08,
        "close_umi_prob": 0.08,
    },
    "dropout": {
        "n_tags": 64,
        "group_size": 7,
        "close_left_prob": 0.78,
        "n_genes": 10,
        "n_mols": 560,
        "depth_mean": 3.6,
        "sr_capture": 0.30,
        "sr_unmatched_ratio": 0.38,
        "sr_err_rate": 0.08,
        "spatial_alpha": 0.28,
        "clip_profiles": [
            (0.16, 0.18, 0.28),
            (0.28, 0.20, 0.22),
            (0.34, 0.20, 0.18),
            (0.40, 0.18, 0.16),
        ],
        "sub_rate": 0.0092,
        "ins_rate": 0.0030,
        "del_rate": 0.0032,
        "end_mult": 1.70,
        "tail_mult": 1.90,
        "shorten_prob": 0.20,
        "exon_loss_prob": 0.08,
        "close_umi_prob": 0.08,
    },
    "crowd": {
        "n_tags": 64,
        "group_size": 8,
        "close_left_prob": 0.88,
        "n_genes": 5,           # concentrated expression into fewer genes
        "n_mols": 620,
        "depth_mean": 3.5,
        "sr_capture": 0.68,
        "sr_unmatched_ratio": 1.25,
        "sr_err_rate": 0.16,
        "spatial_alpha": 0.20,  # skewed spatial abundance with multi-spot competition
        "clip_profiles": [
            (0.30, 0.18, 0.24),
            (0.42, 0.20, 0.16),
            (0.44, 0.20, 0.16),
            (0.50, 0.18, 0.14),
        ],
        "sub_rate": 0.0098,
        "ins_rate": 0.0032,
        "del_rate": 0.0035,
        "end_mult": 1.70,
        "tail_mult": 1.90,
        "shorten_prob": 0.22,
        "exon_loss_prob": 0.09,
        "close_umi_prob": 0.22,
    },
    "short": {
        "n_tags": 64,
        "group_size": 7,
        "close_left_prob": 0.78,
        "n_genes": 10,
        "n_mols": 560,
        "depth_mean": 3.5,
        "sr_capture": 0.63,
        "sr_unmatched_ratio": 0.90,
        "sr_err_rate": 0.10,
        "spatial_alpha": 0.29,
        "clip_profiles": [
            (0.26, 0.18, 0.24),
            (0.38, 0.20, 0.18),
            (0.42, 0.20, 0.16),
            (0.46, 0.18, 0.14),
        ],
        "sub_rate": 0.0102,
        "ins_rate": 0.0033,
        "del_rate": 0.0036,
        "end_mult": 1.70,
        "tail_mult": 1.90,
        "shorten_prob": 0.78,
        "exon_loss_prob": 0.52,
        "close_umi_prob": 0.12,
    },
    "reload": {
        "n_tags": 64,
        "group_size": 8,
        "close_left_prob": 0.78,
        "n_genes": 10,
        "n_mols": 540,
        "depth_mean": 3.5,
        "sr_capture": 0.65,
        "sr_unmatched_ratio": 3.40,
        "sr_err_rate": 0.26,
        "spatial_alpha": 0.32,
        "clip_profiles": [
            # Abrupt degradation -> recovery -> degradation -> recovery
            (0.58, 0.18, 0.10),
            (0.04, 0.08, 0.30),
            (0.62, 0.16, 0.10),
            (0.05, 0.08, 0.30),
        ],
        "sub_rate": 0.0100,
        "ins_rate": 0.0033,
        "del_rate": 0.0035,
        "end_mult": 1.70,
        "tail_mult": 1.90,
        "shorten_prob": 0.22,
        "exon_loss_prob": 0.09,
        "close_umi_prob": 0.10,
    },
}


def rc(seq: str) -> str:
    return seq.translate(RC_TRANS)[::-1]


def random_seq(rng: np.random.Generator, length: int) -> str:
    return "".join(BASES[rng.integers(0, 4, size=length)])


def random_umi(rng: np.random.Generator) -> str:
    p1 = "".join(BASES[rng.integers(0, 4, size=7)])
    p2 = "".join(NON_T_BASES[rng.integers(0, 3, size=2)])
    return p1 + p2


def mutate_one_base_umi(rng: np.random.Generator, umi: str) -> str:
    pos = int(rng.integers(0, 9))
    alphabet = "ACGT" if pos < 7 else "ACG"
    choices = [b for b in alphabet if b != umi[pos]]
    nb = choices[int(rng.integers(0, len(choices)))]
    return umi[:pos] + nb + umi[pos + 1:]


def mutate_one_base_str(rng: np.random.Generator, s: str) -> str:
    pos = int(rng.integers(0, len(s)))
    choices = [b for b in "ACGT" if b != s[pos]]
    nb = choices[int(rng.integers(0, 3))]
    return s[:pos] + nb + s[pos + 1:]


def generate_whitelist(
    rng: np.random.Generator,
    n_tags: int,
    group_size: int = 6,
    close_left_prob: float = 0.75,
) -> List[str]:
    tags: List[str] = []
    seen = set()
    rights_used = set()
    while len(tags) < n_tags:
        rseg = random_seq(rng, RIGHT_LEN)
        if rseg in rights_used:
            continue
        rights_used.add(rseg)
        group_lefts: List[str] = []
        target = min(group_size, n_tags - len(tags))
        while len(group_lefts) < target:
            if group_lefts and rng.random() < close_left_prob:
                base_left = group_lefts[int(rng.integers(0, len(group_lefts)))]
                lseg = mutate_one_base_str(rng, base_left)
            else:
                lseg = random_seq(rng, LEFT_LEN)
            tag = lseg + rseg
            if tag not in seen:
                seen.add(tag)
                group_lefts.append(lseg)
                tags.append(tag)
    rng.shuffle(tags)
    return tags


def generate_gene_isoforms(
    rng: np.random.Generator, n_isoforms: int = 3
) -> Tuple[str, List[dict]]:
    """Generate a 4096-bp gene reference and splice-junction templates with hotspot + variable outer extents."""
    ref = random_seq(rng, 4096)
    templates = []
    for _ in range(n_isoforms):
        n_exons = 3 if rng.random() < 0.85 else 2
        if n_exons == 3:
            # Wide outer exons allow molecule-specific latent 5' TSS and 3' polyA/cleavage extents
            s0_min = int(rng.integers(20, 120))
            e0 = s0_min + int(rng.integers(380, 560))
            s1 = e0 + int(rng.integers(120, 360))
            e1 = s1 + int(rng.integers(160, 260))
            s2 = e1 + int(rng.integers(120, 360))
            e2_max = min(4080, s2 + int(rng.integers(520, 780)))
            hotspots = []
            for _h in range(2):
                hs0 = int(rng.integers(s0_min, e0 - 140))
                he2 = int(rng.integers(s2 + 220, e2_max))
                hotspots.append((hs0, he2))
            templates.append({
                "n_exons": 3,
                "s0_min": s0_min,
                "e0": e0,
                "mid": (s1, e1),
                "s2": s2,
                "e2_max": e2_max,
                "hotspots": hotspots,
            })
        else:
            s0_min = int(rng.integers(20, 180))
            e0 = s0_min + int(rng.integers(420, 620))
            s1 = e0 + int(rng.integers(140, 400))
            e1_max = min(4080, s1 + int(rng.integers(520, 780)))
            hotspots = []
            for _h in range(2):
                hs0 = int(rng.integers(s0_min, e0 - 180))
                he1 = int(rng.integers(s1 + 220, e1_max))
                hotspots.append((hs0, he1))
            templates.append({
                "n_exons": 2,
                "s0_min": s0_min,
                "e0": e0,
                "s1": s1,
                "e1_max": e1_max,
                "hotspots": hotspots,
            })
    return ref, templates


def sample_molecule_extent(
    rng: np.random.Generator,
    tmpl: dict,
    hotspot_prob: float = 0.25,
) -> Tuple[Tuple[int, int], ...]:
    """Sample a molecule's latent exon coordinates (mixture of shared hotspots and molecule-specific outer ends)."""
    use_hot = rng.random() < hotspot_prob
    if tmpl["n_exons"] == 3:
        if use_hot:
            s0, e2 = tmpl["hotspots"][int(rng.integers(0, len(tmpl["hotspots"])))]
        else:
            s0 = int(rng.integers(tmpl["s0_min"], tmpl["e0"] - 140))
            e2 = int(rng.integers(tmpl["s2"] + 220, tmpl["e2_max"]))
        return ((s0, tmpl["e0"]), tmpl["mid"], (tmpl["s2"], e2))
    else:
        if use_hot:
            s0, e1 = tmpl["hotspots"][int(rng.integers(0, len(tmpl["hotspots"])))]
        else:
            s0 = int(rng.integers(tmpl["s0_min"], tmpl["e0"] - 180))
            e1 = int(rng.integers(tmpl["s1"] + 220, tmpl["e1_max"]))
        return ((s0, tmpl["e0"]), (tmpl["s1"], e1))


def sample_read_blocks(
    rng: np.random.Generator,
    latent_exons: Tuple[Tuple[int, int], ...],
    shorten_prob: float,
    exon_loss_prob: float,
) -> List[Tuple[int, int]]:
    exons = [list(e) for e in latent_exons]
    d3 = int(rng.integers(-4, 5))
    exons[-1][1] = max(exons[-1][0] + 60, min(4096, exons[-1][1] + d3))

    if len(exons) == 3 and rng.random() < exon_loss_prob:
        exons = exons[1:]
        max_trim = max(0, (exons[0][1] - exons[0][0]) + (exons[1][1] - exons[1][0]) - 245)
        max_trim = min(max_trim, exons[0][1] - exons[0][0] - 50)
        if max_trim > 4 and rng.random() < 0.7:
            trim = int(rng.integers(0, max_trim + 1))
            exons[0][0] += trim
        else:
            d5 = int(rng.integers(-4, 5))
            exons[0][0] = max(0, min(exons[0][1] - 50, exons[0][0] + d5))
    elif rng.random() < shorten_prob:
        spliced = sum(e[1] - e[0] for e in exons)
        max_trim = min(exons[0][1] - exons[0][0] - 35, spliced - 245)
        if max_trim > 10:
            trim = int(rng.integers(8, max_trim + 1))
            exons[0][0] += trim
        else:
            d5 = int(rng.integers(-4, 5))
            exons[0][0] = max(0, min(exons[0][1] - 35, exons[0][0] + d5))
    else:
        d5 = int(rng.integers(-4, 5))
        exons[0][0] = max(0, min(exons[0][1] - 35, exons[0][0] + d5))

    return [(int(s), int(e)) for s, e in exons]


def mutate_tag_region(
    rng: np.random.Generator,
    tag: str,
    umi: str,
    clip_len: int,
    sub_rate: float,
    ins_rate: float,
    del_rate: float,
    end_mult: float,
    tail_mult: float,
) -> Tuple[str, List[int]]:
    clean = PRIMER + tag[:LEFT_LEN] + LINKER + tag[LEFT_LEN:] + umi + TAIL
    surv = clean[clip_len:]
    n = len(surv)
    tail_start = n - TAIL_LEN

    out_chars: List[str] = []
    out_quals: List[int] = []

    r_op = rng.random(n)
    r_ins = rng.random(n)

    for i, ch in enumerate(surv):
        mult = 1.0
        if i < 8:
            mult *= end_mult
        if i >= tail_start:
            mult *= tail_mult

        p_sub = min(0.45, sub_rate * mult)
        p_del = min(0.25, del_rate * mult)
        p_ins = min(0.25, ins_rate * mult)

        u = r_op[i]
        if u < p_del:
            pass
        elif u < p_del + p_sub:
            idx = int(rng.integers(0, 3))
            alt = [b for b in "ACGT" if b != ch][idx]
            out_chars.append(alt)
            out_quals.append(int(rng.integers(5, 17)))
        else:
            out_chars.append(ch)
            out_quals.append(int(rng.integers(9, 24)))

        if r_ins[i] < p_ins:
            if i >= tail_start and rng.random() < 0.7:
                ins_b = "T"
            else:
                ins_b = BASES[int(rng.integers(0, 4))]
            out_chars.append(ins_b)
            out_quals.append(int(rng.integers(5, 16)))

    return "".join(out_chars), out_quals


def sample_clip_len(rng: np.random.Generator, profile: Tuple[float, float, float]) -> int:
    p_full, p_partial, p_primer = profile
    u = rng.random()
    if u < p_full:
        return 29
    if u < p_full + p_partial:
        return int(rng.integers(22, 29))
    if u < p_full + p_partial + p_primer:
        return int(rng.integers(1, 22))
    return 0


def generate_panel(regime: str, panel_idx: int, base_seed: int = 710239) -> dict:
    cfg = REGIME_CONFIGS[regime]
    reg_id = REGIME_ORDER.index(regime)
    seed = base_seed + reg_id * 1009 + panel_idx * 97
    rng = np.random.default_rng(seed)

    whitelist = generate_whitelist(
        rng,
        n_tags=cfg["n_tags"],
        group_size=cfg["group_size"],
        close_left_prob=cfg["close_left_prob"],
    )
    n_tags = len(whitelist)
    n_genes = cfg["n_genes"]

    gene_ids = []
    used_g = set()
    for _ in range(n_genes):
        gid = int(rng.integers(-50, 500))
        while gid in used_g:
            gid = int(rng.integers(-50, 500))
        used_g.add(gid)
        gene_ids.append(gid)

    gene_refs = {}
    gene_isos = {}
    gene_spot_probs = {}
    gene_weights = rng.dirichlet(np.full(n_genes, 1.2))
    for g in gene_ids:
        ref, isos = generate_gene_isoforms(rng, n_isoforms=int(rng.integers(2, 5)))
        gene_refs[g] = ref
        gene_isos[g] = isos
        raw_p = rng.dirichlet(np.full(n_tags, cfg["spatial_alpha"]))
        gene_spot_probs[g] = raw_p

    n_mols = cfg["n_mols"]
    close_umi_prob = cfg.get("close_umi_prob", 0.08)
    molecules = []
    seen_mol_keys = set()
    gene_mols: Dict[int, List[Tuple[str, str]]] = {g: [] for g in gene_ids}

    for _ in range(n_mols):
        g = gene_ids[int(rng.choice(n_genes, p=gene_weights))]
        tag = whitelist[int(rng.choice(n_tags, p=gene_spot_probs[g]))]

        if gene_mols[g] and rng.random() < close_umi_prob:
            _, base_umi = gene_mols[g][int(rng.integers(0, len(gene_mols[g])))]
            umi = mutate_one_base_umi(rng, base_umi)
        else:
            umi = random_umi(rng)

        while (g, tag, umi) in seen_mol_keys:
            umi = random_umi(rng)
        seen_mol_keys.add((g, tag, umi))
        gene_mols[g].append((tag, umi))

        isos = gene_isos[g]
        tmpl = isos[int(rng.integers(0, len(isos)))]
        iso = sample_molecule_extent(rng, tmpl, hotspot_prob=(0.35 if regime == "crowd" else 0.22))
        depth = 1 + int(rng.negative_binomial(1.8, 1.8 / (1.8 + (cfg["depth_mean"] - 1.0))))
        depth = min(depth, 16)

        if rng.random() < 0.22:
            b_probs = np.zeros(4)
            b_probs[int(rng.integers(0, 4))] = 1.0
        else:
            b_probs = rng.dirichlet([0.9, 0.9, 0.9, 0.9])
        read_batches = rng.choice(4, size=depth, p=b_probs)

        molecules.append({
            "gene": g,
            "tag": tag,
            "umi": umi,
            "iso": iso,
            "batches": read_batches,
        })

    short_reads: Dict[int, Tuple[Tuple[str, str, int], ...]] = {}
    sr_keys_by_gene: Dict[int, Dict[Tuple[str, str], int]] = {g: {} for g in gene_ids}

    for m in molecules:
        if rng.random() < cfg["sr_capture"]:
            g, tag, umi = m["gene"], m["tag"], m["umi"]
            cnt = 1 + int(rng.negative_binomial(1.2, 0.18))
            sr_keys_by_gene[g][(tag, umi)] = cnt

    n_unmatched = int(round(n_mols * cfg["sr_unmatched_ratio"]))
    for _ in range(n_unmatched):
        g = gene_ids[int(rng.choice(n_genes, p=gene_weights))]
        tag = whitelist[int(rng.choice(n_tags, p=gene_spot_probs[g]))]
        if gene_mols[g] and rng.random() < 0.14:
            _, base_umi = gene_mols[g][int(rng.integers(0, len(gene_mols[g])))]
            umi = base_umi if rng.random() < 0.5 else mutate_one_base_umi(rng, base_umi)
        else:
            umi = random_umi(rng)
        if (tag, umi) not in sr_keys_by_gene[g]:
            cnt = 1 + int(rng.negative_binomial(1.0, 0.22))
            sr_keys_by_gene[g][(tag, umi)] = cnt

    for g in gene_ids:
        existing = list(sr_keys_by_gene[g].items())
        for (tag, umi), cnt in existing:
            if cnt >= 3 and rng.random() < cfg["sr_err_rate"]:
                err_umi = mutate_one_base_umi(rng, umi)
                if (tag, err_umi) not in sr_keys_by_gene[g]:
                    sr_keys_by_gene[g][(tag, err_umi)] = int(rng.integers(1, 3))

    for g in gene_ids:
        items = [(tag, umi, int(cnt)) for (tag, umi), cnt in sr_keys_by_gene[g].items()]
        rng.shuffle(items)
        if items:
            short_reads[g] = tuple(items)

    batches_raw: List[List[dict]] = [[] for _ in range(4)]
    for m in molecules:
        g, tag, umi, iso = m["gene"], m["tag"], m["umi"], m["iso"]
        ref = gene_refs[g]
        for b_idx in m["batches"]:
            b_idx = int(b_idx)
            blocks = sample_read_blocks(rng, iso, cfg["shorten_prob"], cfg["exon_loss_prob"])
            insert_fwd = "".join(ref[s:e] for s, e in blocks)
            insert_rc = rc(insert_fwd)
            insert_q = [15] * len(insert_rc)

            clip_len = sample_clip_len(rng, cfg["clip_profiles"][b_idx])
            read_err_scale = float(rng.uniform(0.75, 1.35))
            tag_seq, tag_q = mutate_tag_region(
                rng,
                tag,
                umi,
                clip_len=clip_len,
                sub_rate=cfg["sub_rate"] * read_err_scale,
                ins_rate=cfg["ins_rate"] * read_err_scale,
                del_rate=cfg["del_rate"] * read_err_scale,
                end_mult=cfg["end_mult"],
                tail_mult=cfg["tail_mult"],
            )

            full_seq = tag_seq + insert_rc
            full_q = tag_q + insert_q
            assert len(full_seq) >= 240, f"Read too short: {len(full_seq)}"

            if rng.random() < 0.5:
                rc_full = rc(full_seq)
                rc_q = full_q[::-1]
                obs_seq = rc_full[:120] + rc_full[-120:]
                obs_q = rc_q[:120] + rc_q[-120:]
            else:
                obs_seq = full_seq[:120] + full_seq[-120:]
                obs_q = full_q[:120] + full_q[-120:]

            batches_raw[b_idx].append({
                "read": (g, blocks, obs_seq, obs_q),
                "truth": (g, tag, umi),
            })

    batches: List[List[Tuple]] = []
    truth_by_read: List[Tuple[int, str, str]] = []
    blocks_by_read: List[List[Tuple[int, int]]] = []
    for b_idx in range(4):
        order = rng.permutation(len(batches_raw[b_idx]))
        b_reads = []
        for idx in order:
            rec = batches_raw[b_idx][int(idx)]
            b_reads.append(rec["read"])
            truth_by_read.append(rec["truth"])
            blocks_by_read.append(rec["read"][1])
        batches.append(b_reads)

    return {
        "regime": regime,
        "panel_idx": panel_idx,
        "whitelist": whitelist,
        "short_reads": short_reads,
        "batches": batches,
        "truth_by_read": truth_by_read,
        "blocks_by_read": blocks_by_read,
    }


def _make_clean_read(
    rng: np.random.Generator,
    gene: int,
    tag: str,
    umi: str,
    blocks: List[Tuple[int, int]],
    ref: str,
    clip_len: int = 0,
    revcomp: bool = False,
    sub_rate: float = 0.005,
    ins_rate: float = 0.002,
    del_rate: float = 0.002,
) -> Tuple[int, List[Tuple[int, int]], str, List[int]]:
    insert_fwd = "".join(ref[s:e] for s, e in blocks)
    insert_rc = rc(insert_fwd)
    insert_q = [15] * len(insert_rc)
    tag_seq, tag_q = mutate_tag_region(
        rng, tag, umi, clip_len, sub_rate, ins_rate, del_rate, 1.2, 1.2
    )
    full_seq = tag_seq + insert_rc
    full_q = tag_q + insert_q
    if revcomp:
        rc_full = rc(full_seq)
        rc_q = full_q[::-1]
        return (gene, blocks, rc_full[:120] + rc_full[-120:], rc_q[:120] + rc_q[-120:])
    return (gene, blocks, full_seq[:120] + full_seq[-120:], full_q[:120] + full_q[-120:])


def generate_structural_probes(base_seed: int = 990239) -> List[dict]:
    """Generate structural & boundary probes strictly covering all CONTRACT.md requirements."""
    rng = np.random.default_rng(base_seed)
    probes = []

    # 1. Single read, 1 tag, 1 gene, empty fragment table
    ref1, isos1 = generate_gene_isoforms(rng, 1)
    ext1 = list(sample_molecule_extent(rng, isos1[0]))
    t1 = random_seq(rng, 14)
    u1 = random_umi(rng)
    r1 = _make_clean_read(rng, 0, t1, u1, ext1, ref1, clip_len=0, revcomp=False, sub_rate=0.0, ins_rate=0.0, del_rate=0.0)
    probes.append({
        "name": "struct_single_read",
        "whitelist": [t1],
        "short_reads": {},
        "batches": [[r1]],
    })

    # 2. Close tags (shared 6-bp right segment, 1-bp left differences), 2 batches
    wl2 = generate_whitelist(rng, n_tags=8, group_size=8, close_left_prob=1.0)
    ref2, isos2 = generate_gene_isoforms(rng, 2)
    b2_0 = []
    b2_1 = []
    sr2 = []
    for idx in range(8):
        u = random_umi(rng)
        ext = list(sample_molecule_extent(rng, isos2[idx % len(isos2)]))
        sr2.append((wl2[idx], u, 5 + idx))
        b2_0.append(_make_clean_read(rng, 11, wl2[idx], u, ext, ref2, clip_len=0, revcomp=(idx % 2 == 1)))
        b2_1.append(_make_clean_read(rng, 11, wl2[idx], u, ext, ref2, clip_len=29, revcomp=(idx % 2 == 0)))
    probes.append({
        "name": "struct_close_tags",
        "whitelist": wl2,
        "short_reads": {11: tuple(sr2)},
        "batches": [b2_0, b2_1],
    })

    # 3. Mixed orientation + severely degraded linker read (no crash on orientation fallback)
    wl3 = generate_whitelist(rng, n_tags=12, group_size=4, close_left_prob=0.7)
    ref3, isos3 = generate_gene_isoforms(rng, 2)
    b3 = []
    for i in range(10):
        ext = list(sample_molecule_extent(rng, isos3[0]))
        b3.append(_make_clean_read(rng, 7, wl3[i], random_umi(rng), ext, ref3, clip_len=(0 if i % 2 == 0 else 25), revcomp=(i % 2 == 1)))
    # Add a heavily corrupted tag read (all errors in linker) to ensure safe handling
    bad_seq = random_seq(rng, 240)
    bad_q = [int(x) for x in rng.integers(5, 16, size=240)]
    b3.append((7, list(sample_molecule_extent(rng, isos3[0])), bad_seq, bad_q))
    probes.append({
        "name": "struct_mixed_orientation",
        "whitelist": wl3,
        "short_reads": {},
        "batches": [b3],
    })

    # 4. Arbitrary gene IDs (negative, zero, large noncontiguous) + short-only & long-only genes
    wl4 = generate_whitelist(rng, n_tags=16, group_size=4, close_left_prob=0.7)
    gids4 = [-1001, -7, 0, 987654]
    sr4 = {
        -1001: ((wl4[0], random_umi(rng), 4),),
        -9999: ((wl4[1], random_umi(rng), 8),),  # gene absent from long reads
        987654: ((wl4[2], random_umi(rng), 3),),
    }
    b4_0 = []
    b4_1 = []
    for idx, g in enumerate(gids4):
        refg, isog = generate_gene_isoforms(rng, 2)
        ext = list(sample_molecule_extent(rng, isog[0]))
        u = random_umi(rng)
        b4_0.append(_make_clean_read(rng, g, wl4[idx], u, ext, refg, clip_len=5, revcomp=(idx % 2 == 0)))
        if idx != 1:  # gene -7 absent from batch 1
            b4_1.append(_make_clean_read(rng, g, wl4[idx], u, ext, refg, clip_len=24, revcomp=(idx % 2 == 1)))
    probes.append({
        "name": "struct_arbitrary_gene_ids",
        "whitelist": wl4,
        "short_reads": sr4,
        "batches": [b4_0, b4_1],
    })

    # 5. Max whitelist size (128 tags) and max gene count (16 genes)
    wl5 = generate_whitelist(rng, n_tags=128, group_size=8, close_left_prob=0.8)
    gids5 = list(range(-8, 8))
    b5_0 = []
    b5_1 = []
    sr5 = {}
    for gi, g in enumerate(gids5):
        refg, isog = generate_gene_isoforms(rng, 2)
        sr_list = []
        for k in range(3):
            t = wl5[(gi * 7 + k) % 128]
            u = random_umi(rng)
            ext = list(sample_molecule_extent(rng, isog[k % len(isog)]))
            sr_list.append((t, u, 4 + k))
            b5_0.append(_make_clean_read(rng, g, t, u, ext, refg, clip_len=0, revcomp=(k % 2 == 0)))
            b5_1.append(_make_clean_read(rng, g, t, u, ext, refg, clip_len=29, revcomp=(k % 2 == 1)))
        sr5[g] = tuple(sr_list)
    probes.append({
        "name": "struct_max_128_tags_16_genes",
        "whitelist": wl5,
        "short_reads": sr5,
        "batches": [b5_0, b5_1],
    })

    # 6. Multi-batch gaps (molecule in batch 0 and batch 3, absent in batches 1 & 2) + empty fragment table
    wl6 = generate_whitelist(rng, n_tags=24, group_size=6, close_left_prob=0.75)
    ref6a, iso6a = generate_gene_isoforms(rng, 2)
    ref6b, iso6b = generate_gene_isoforms(rng, 2)
    ext6a = list(sample_molecule_extent(rng, iso6a[0]))
    ext6b = list(sample_molecule_extent(rng, iso6b[0]))
    ua, ub = random_umi(rng), random_umi(rng)
    b6 = [
        [_make_clean_read(rng, 10, wl6[0], ua, ext6a, ref6a, clip_len=0, revcomp=False)],
        [_make_clean_read(rng, 20, wl6[1], ub, ext6b, ref6b, clip_len=10, revcomp=True)],
        [_make_clean_read(rng, 20, wl6[1], ub, ext6b, ref6b, clip_len=28, revcomp=False)],
        [_make_clean_read(rng, 10, wl6[0], ua, ext6a, ref6a, clip_len=29, revcomp=True)],
    ]
    probes.append({
        "name": "struct_batch_gaps_and_empty_sr",
        "whitelist": wl6,
        "short_reads": {},
        "batches": b6,
    })

    return probes


def score_panel(
    truth_by_read: List[Tuple[int, str, str]],
    blocks_by_read: List[List[Tuple[int, int]]],
    batch_outputs: List[List[Tuple[int, Tuple[str, str], List[int]]]],
) -> Dict[str, float]:
    """Compute exact 5 CONTRACT.md losses in unrounded Python binary64."""
    n_reads = len(truth_by_read)
    assert n_reads > 0

    def rank_key(rid: int) -> Tuple[int, int, int]:
        blks = blocks_by_read[rid]
        return (len(blks), blks[-1][1] - blks[0][0], -rid)

    true_fams: Dict[Tuple[int, str, str], List[int]] = {}
    for rid, tkey in enumerate(truth_by_read):
        true_fams.setdefault(tkey, []).append(rid)
    true_reps = {k: max(rids, key=rank_key) for k, rids in true_fams.items()}
    T = set(true_fams.keys())
    M = len(T)
    R = {(k, rep) for k, rep in true_reps.items()}

    pred_key_by_read: List[Tuple[int, str, str] | None] = [None] * n_reads
    pred_fams: Dict[Tuple[int, str, str], List[int]] = {}
    pred_batch_reps: Dict[Tuple[int, str, str], List[int]] = {}

    for batch_out in batch_outputs:
        for rep_id, (tag, umi), member_ids in batch_out:
            gene = truth_by_read[member_ids[0]][0]
            gkey = (gene, tag, umi)
            pred_batch_reps.setdefault(gkey, []).append(rep_id)
            fam = pred_fams.setdefault(gkey, [])
            for rid in member_ids:
                pred_key_by_read[rid] = gkey
                fam.append(rid)

    pred_reps = {k: max(reps, key=rank_key) for k, reps in pred_batch_reps.items()}
    H = set(pred_fams.keys())
    S = {(k, rep) for k, rep in pred_reps.items()}

    spatial_wrong = 0
    identity_wrong = 0
    jaccard_sum = 0.0

    true_sets = {k: set(v) for k, v in true_fams.items()}
    pred_sets = {k: set(v) for k, v in pred_fams.items()}

    for rid in range(n_reads):
        tk = truth_by_read[rid]
        pk = pred_key_by_read[rid]
        if pk is None:
            spatial_wrong += 1
            identity_wrong += 1
        else:
            if pk[1] != tk[1]:
                spatial_wrong += 1
            if pk != tk:
                identity_wrong += 1
            A = true_sets[tk]
            B = pred_sets[pk]
            inter = len(A & B)
            union = len(A) + len(B) - inter
            jaccard_sum += inter / union

    return {
        "spatial": spatial_wrong / n_reads,
        "identity": identity_wrong / n_reads,
        "family": 1.0 - (jaccard_sum / n_reads),
        "phantom": len(H - T) / M,
        "lost_rep": len(R - S) / M,
    }
