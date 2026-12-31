"""Independent hidden workload generator and exact contract scorer."""
import random
from collections import defaultdict

PRIMER = "TACACGACGCTCTTCCGATCT"       # 21 bp
LINKER = "TCTTCAGCGTTCCCGAGA"          # 18 bp
TAIL = "T" * 30                        # 30 bp
BASES = "ACGT"
NON_T = "ACG"
COMP = str.maketrans("ACGT", "TGCA")

REGIME_ORDER = ("wash", "burst", "crowd", "reload")
METRIC_ORDER = ("spatial", "family", "phantom", "lost_rep", "escape")
PANELS_PER_REGIME = 19

LIMITS = {
    "wash":   {"spatial": 0.041292, "family": 0.050731, "phantom": 0.15389,  "lost_rep": 0.111781, "escape": 0.242333},
    "burst":  {"spatial": 0.049437, "family": 0.080865, "phantom": 0.186274, "lost_rep": 0.129025, "escape": 0.270502},
    "crowd":  {"spatial": 0.056416, "family": 0.098453, "phantom": 0.246057, "lost_rep": 0.175956, "escape": 0.364335},
    "reload": {"spatial": 0.054879, "family": 0.071918, "phantom": 0.197225, "lost_rep": 0.137014, "escape": 0.293798},
    "pooled": {"spatial": 0.049825, "family": 0.074474, "phantom": 0.193221, "lost_rep": 0.136578, "escape": 0.288795},
}

REGIME_SEEDS = {'wash': 25963664265261230, 'burst': 22233549039449465, 'crowd': 54657193146364072, 'reload': 63621985663825977}

REGIME_CFG = {
    "wash": {
        "n_tags": (44, 68),
        "n_genes": (6, 9),
        "mols_per_gene": (15, 25),
        "p_neighbor_umi": 0.12,
        "p_sr_dropout": 0.11,
        "p_sr_umi_err": 0.06,
        "sr_unmatched_ratio": 0.35,
        "recomb_frac_batch": (0.08, 0.10, 0.12, 0.09),
        "p_pcr_umi": 0.010,
        "p_shorten": 0.32,
        "isoform_conc": 1.3,
        "end_step": (42, 80),
        "fstart_sigma": 14.0,
        "fstart_outlier": 0.13,
        "batch_clip": [
            (0.90, 0, 8, 12, 22),
            (0.62, 5, 17, 19, 28),
            (0.46, 10, 23, 23, 29),
            (0.30, 15, 26, 25, 29),
        ],
        "batch_err": [0.0048, 0.0060, 0.0072, 0.0080],
        "indel_share": 0.19,
        "end_err_mult": 1.8,
        "tail_err_mult": 2.3,
        "p_same_end_recomb": 0.76,
    },
    "burst": {
        "n_tags": (44, 68),
        "n_genes": (6, 9),
        "mols_per_gene": (15, 25),
        "p_neighbor_umi": 0.13,
        "p_sr_dropout": 0.13,
        "p_sr_umi_err": 0.07,
        "sr_unmatched_ratio": 0.40,
        "recomb_frac_batch": (0.09, 0.12, 0.11, 0.09),
        "p_pcr_umi": 0.015,
        "p_shorten": 0.34,
        "isoform_conc": 1.2,
        "end_step": (42, 80),
        "fstart_sigma": 14.5,
        "fstart_outlier": 0.14,
        "batch_clip": [
            (0.80, 0, 12, 14, 26),
            (0.66, 0, 15, 16, 28),
            (0.70, 0, 14, 15, 27),
            (0.78, 0, 12, 14, 26),
        ],
        "batch_err": [0.011, 0.017, 0.0145, 0.012],
        "indel_share": 0.22,
        "end_err_mult": 2.2,
        "tail_err_mult": 2.6,
        "p_same_end_recomb": 0.75,
    },
    "crowd": {
        "n_tags": (34, 52),
        "n_genes": (6, 8),
        "mols_per_gene": (20, 32),
        "p_neighbor_umi": 0.23,
        "p_sr_dropout": 0.25,
        "p_sr_umi_err": 0.08,
        "sr_unmatched_ratio": 0.45,
        "recomb_frac_batch": (0.10, 0.13, 0.14, 0.11),
        "p_pcr_umi": 0.016,
        "p_shorten": 0.36,
        "isoform_conc": 0.52,
        "end_step": (38, 72),
        "fstart_sigma": 16.5,
        "fstart_outlier": 0.16,
        "batch_clip": [
            (0.80, 0, 13, 15, 27),
            (0.72, 2, 15, 17, 28),
            (0.68, 4, 17, 19, 29),
            (0.78, 2, 14, 17, 28),
        ],
        "batch_err": [0.0075, 0.0095, 0.0110, 0.0090],
        "indel_share": 0.20,
        "end_err_mult": 1.9,
        "tail_err_mult": 2.3,
        "p_same_end_recomb": 0.70,
    },
    "reload": {
        "n_tags": (44, 68),
        "n_genes": (6, 9),
        "mols_per_gene": (15, 25),
        "p_neighbor_umi": 0.14,
        "p_sr_dropout": 0.15,
        "p_sr_umi_err": 0.08,
        "sr_unmatched_ratio": 2.20,
        "recomb_frac_batch": (0.07, 0.16, 0.12, 0.07),
        "p_pcr_umi": 0.012,
        "p_shorten": 0.34,
        "isoform_conc": 1.15,
        "end_step": (42, 78),
        "fstart_sigma": 15.0,
        "fstart_outlier": 0.15,
        "batch_clip": [
            (0.90, 0, 8, 10, 20),
            (0.32, 14, 25, 24, 29),
            (0.60, 7, 20, 20, 29),
            (0.90, 0, 8, 10, 18),
        ],
        "batch_err": [0.0052, 0.0145, 0.0098, 0.0052],
        "indel_share": 0.20,
        "end_err_mult": 2.1,
        "tail_err_mult": 2.5,
        "p_same_end_recomb": 0.74,
    },
}


def rc(s: str) -> str:
    return s.translate(COMP)[::-1]


def rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices(BASES, k=n))


def rand_umi(rng: random.Random) -> str:
    return "".join(rng.choices(BASES, k=7)) + "".join(rng.choices(NON_T, k=2))


def mutate_umi(rng: random.Random, umi: str) -> str:
    pos = rng.randrange(9)
    alpha = NON_T if pos >= 7 else BASES
    choices = [b for b in alpha if b != umi[pos]]
    return umi[:pos] + rng.choice(choices) + umi[pos + 1:]


def mutate_tag_left(rng: random.Random, tag: str, n_mut: int = 1) -> str:
    chars = list(tag)
    positions = rng.sample(range(8), n_mut)
    for p in positions:
        chars[p] = rng.choice([b for b in BASES if b != chars[p]])
    return "".join(chars)


def make_whitelist(rng: random.Random, n_tags: int) -> list:
    tags = []
    seen = set()

    def add_tag(t):
        if t not in seen:
            seen.add(t)
            tags.append(t)
            return True
        return False

    n_groups = max(3, n_tags // 8)
    for _ in range(n_groups):
        if len(tags) >= n_tags - 4:
            break
        right = rand_dna(rng, 6)
        base_left = rand_dna(rng, 8)
        base_tag = base_left + right
        if not add_tag(base_tag):
            continue
        grp_sz = rng.choice([2, 2, 3, 3])
        for j in range(1, grp_sz):
            if len(tags) >= n_tags:
                break
            if j == 1:
                cand = mutate_tag_left(rng, base_tag, 1)
            else:
                cand = mutate_tag_left(rng, base_tag, rng.choice([1, 2, 4]))
            add_tag(cand)

    for _ in range(max(2, n_tags // 12)):
        if len(tags) >= n_tags - 1:
            break
        t = rand_dna(rng, 14)
        if add_tag(t):
            add_tag(mutate_tag_left(rng, t, 1))

    while len(tags) < n_tags:
        add_tag(rand_dna(rng, 14))

    rng.shuffle(tags)
    return tags


def make_gene_ref(rng: random.Random) -> str:
    arr = list(rand_dna(rng, 4096))
    for i in range(4, 4096):
        if arr[i] == "T" and arr[i - 1] == "T" and arr[i - 2] == "T" and arr[i - 3] == "T":
            arr[i] = rng.choice("ACG")
    return "".join(arr)


def make_gene_isoforms(rng: random.Random, end_step=(42, 80)):
    e1_s = rng.randint(80, 260)
    e1_e = e1_s + rng.randint(240, 380)
    e1b_s = e1_e + rng.randint(80, 160)
    e1b_e = e1b_s + rng.randint(200, 320)

    e2_s = e1b_e + rng.randint(140, 280)
    e2_e = e2_s + rng.randint(200, 320)

    term_s = e2_e + rng.randint(200, 360)
    end0 = term_s + rng.randint(250, 340)
    ends = [end0]
    for _ in range(rng.choice([2, 3])):
        nxt = ends[-1] + rng.randint(end_step[0], end_step[1])
        if nxt <= 3980:
            ends.append(nxt)

    isoforms = []
    for end in ends:
        isoforms.append(((e1_s, e1_e), (e2_s, e2_e), (term_s, end)))
    isoforms.append(((e1_s, e1_e), (term_s, ends[0])))
    if len(ends) >= 2:
        isoforms.append(((e1_s, e1_e), (term_s, ends[-1])))
    isoforms.append(((e1b_s, e1b_e), (e2_s, e2_e), (term_s, ends[min(1, len(ends) - 1)])))
    return isoforms


def sample_dirichlet_like(rng: random.Random, k: int, alpha: float) -> list:
    vals = [rng.gammavariate(alpha, 1.0) for _ in range(k)]
    s = sum(vals)
    return [v / s for v in vals]


def weighted_choice(rng: random.Random, items, weights):
    return rng.choices(items, weights=weights, k=1)[0]


def sample_clip(rng: random.Random, spec) -> int:
    p_lo, a1, b1, a2, b2 = spec
    if rng.random() < p_lo:
        return rng.randint(a1, b1)
    return rng.randint(a2, b2)


def corrupt_cassette(rng: random.Random, tag: str, umi: str, clip: int,
                     base_err: float, indel_share: float, end_mult: float, tail_mult: float,
                     p_pcr_umi: float):
    if rng.random() < p_pcr_umi:
        umi_tpl = mutate_umi(rng, umi)
    else:
        umi_tpl = umi
    template = PRIMER + tag[:8] + LINKER + tag[8:] + umi_tpl + TAIL

    seq_out = []
    q_out = []
    for pos in range(clip, len(template)):
        base = template[pos]
        rel = pos - clip
        err = base_err
        if rel < 10:
            err *= end_mult
        if pos >= 62:
            err *= tail_mult
        err = min(err, 0.35)
        if pos >= 62:
            p_sub = err * 0.30
            p_del = err * 0.36
            p_ins = err * 0.34
        else:
            p_sub = err * (1.0 - indel_share)
            p_del = err * (indel_share * 0.52)
            p_ins = err * (indel_share * 0.48)

        u = rng.random()
        if u < p_del:
            continue
        elif u < p_del + p_ins:
            seq_out.append(rng.choice(BASES))
            q_out.append(rng.randint(5, 15))
            if rng.random() < p_sub:
                seq_out.append(rng.choice([b for b in BASES if b != base]))
                q_out.append(rng.randint(5, 16))
            else:
                seq_out.append(base)
                q_out.append(rng.randint(9, 23))
        elif u < p_del + p_ins + p_sub:
            seq_out.append(rng.choice([b for b in BASES if b != base]))
            q_out.append(rng.randint(5, 16))
        else:
            seq_out.append(base)
            q_out.append(rng.randint(9, 23))

    return "".join(seq_out), q_out


def observe_blocks(rng: random.Random, latent_blocks: tuple, p_shorten: float):
    blocks = [list(b) for b in latent_blocks]
    if rng.random() < p_shorten:
        if len(blocks) == 3 and rng.random() < 0.42:
            blocks = blocks[1:]
            max_trim = max(0, (blocks[0][1] - blocks[0][0]) - 60)
            if max_trim > 10 and rng.random() < 0.5:
                blocks[0][0] += rng.randint(5, min(90, max_trim))
        else:
            max_trim = max(0, (blocks[0][1] - blocks[0][0]) - 60)
            if max_trim > 15:
                blocks[0][0] += rng.randint(12, min(140, max_trim))
    d5 = rng.randint(-4, 4)
    d3 = rng.randint(-4, 4)
    blocks[0][0] = max(0, min(blocks[0][1] - 30, blocks[0][0] + d5))
    blocks[-1][1] = max(blocks[-1][0] + 200, min(4096, blocks[-1][1] + d3))
    return tuple((b[0], b[1]) for b in blocks)


def make_read(rng: random.Random, gene_id: int, gene_ref: str,
              cass_tag: str, cass_umi: str, insert_latent_blocks: tuple,
              clip: int, base_err: float, indel_share: float, end_mult: float, tail_mult: float,
              p_pcr_umi: float, p_shorten: float, force_rc=None):
    obs_blocks = observe_blocks(rng, insert_latent_blocks, p_shorten)
    spliced = "".join(gene_ref[s:e] for s, e in obs_blocks)
    insert_seq = rc(spliced)
    insert_q = [15] * len(insert_seq)
    c_seq, c_q = corrupt_cassette(
        rng, cass_tag, cass_umi, clip, base_err, indel_share, end_mult, tail_mult, p_pcr_umi
    )
    full_seq = c_seq + insert_seq
    full_q = c_q + insert_q
    assert len(full_seq) >= 240, f"short read {len(full_seq)}"
    use_rc = (rng.random() < 0.5) if force_rc is None else force_rc
    if use_rc:
        full_seq = rc(full_seq)
        full_q = full_q[::-1]
    seq_240 = full_seq[:120] + full_seq[-120:]
    q_240 = full_q[:120] + full_q[-120:]
    return (gene_id, [list(b) for b in obs_blocks], seq_240, q_240)


def sample_frag_start(rng: random.Random, term_start: int, latent_3p: int,
                      d_pref: int, sigma: float, p_outlier: float) -> int:
    max_d = min(210, latent_3p - term_start)
    if rng.random() >= p_outlier:
        d = int(round(rng.gauss(d_pref, sigma)))
    else:
        d = rng.randint(25, max_d)
    d = max(25, min(max_d, d))
    return latent_3p - d


def generate_panel(regime: str, seed: int, *, preparation=None):
    rng = random.Random(seed)
    cfg = REGIME_CFG[regime]
    if preparation is not None:
        cfg = cfg.copy()
        for key, factors in PREPARATIONS.items():
            cfg[key] *= factors[preparation]

    n_tags = rng.randint(*cfg["n_tags"])
    whitelist = make_whitelist(rng, n_tags)
    n_genes = rng.randint(*cfg["n_genes"])
    gene_ids = list(range(n_genes))

    short_reads = {}
    fragment_starts = {}
    batches = [[], [], [], []]
    batch_truth = [[], [], [], []]

    for g in gene_ids:
        gene_ref = make_gene_ref(rng)
        isoforms = make_gene_isoforms(rng, cfg["end_step"])
        iso_weights = sample_dirichlet_like(rng, len(isoforms), cfg["isoform_conc"])
        d_pref = rng.randint(68, 145)

        n_active = max(6, min(n_tags, int(n_tags * rng.uniform(0.35, 0.70))))
        active_tags = rng.sample(whitelist, n_active)
        tag_alpha = 0.45 if regime == "crowd" else 0.75
        tag_weights = sample_dirichlet_like(rng, n_active, tag_alpha)

        n_mols = rng.randint(*cfg["mols_per_gene"])
        mols = []
        used_keys = set()
        by_tag = defaultdict(list)

        for _ in range(n_mols):
            tag = weighted_choice(rng, active_tags, tag_weights)
            umi = None
            if by_tag[tag] and rng.random() < cfg["p_neighbor_umi"]:
                parent_umi = rng.choice(by_tag[tag])
                for _try in range(10):
                    cand = mutate_umi(rng, parent_umi)
                    if (tag, cand) not in used_keys:
                        umi = cand
                        break
            if umi is None:
                while True:
                    cand = rand_umi(rng)
                    if (tag, cand) not in used_keys:
                        umi = cand
                        break
            used_keys.add((tag, umi))
            by_tag[tag].append(umi)
            iso = weighted_choice(rng, isoforms, iso_weights)
            u = rng.random()
            if u < 0.22:
                depth = 1
            elif u < 0.48:
                depth = 2
            elif u < 0.78:
                depth = rng.randint(3, 5)
            else:
                depth = rng.randint(6, 10)
            mols.append({"tag": tag, "umi": umi, "iso": iso, "depth": depth})

        sr_map = {}
        fs_map = {}
        for m in mols:
            if rng.random() >= cfg["p_sr_dropout"]:
                key = (m["tag"], m["umi"])
                cnt = max(1, int(round(rng.expovariate(1.0 / 10.0))) + 1)
                term_s, latent_3p = m["iso"][-1]
                fstart = sample_frag_start(rng, term_s, latent_3p, d_pref, cfg["fstart_sigma"], cfg["fstart_outlier"])
                sr_map[key] = cnt
                fs_map[key] = fstart
                if rng.random() < cfg["p_sr_umi_err"]:
                    err_umi = mutate_umi(rng, m["umi"])
                    ekey = (m["tag"], err_umi)
                    if ekey not in sr_map and ekey not in used_keys:
                        sr_map[ekey] = rng.randint(1, 2)
                        fs_map[ekey] = fstart

        n_unmatched = max(2, int(round(n_mols * cfg["sr_unmatched_ratio"])))
        for _ in range(n_unmatched):
            tag = weighted_choice(rng, active_tags, tag_weights) if rng.random() < 0.75 else rng.choice(whitelist)
            if by_tag[tag] and rng.random() < 0.25:
                umi = mutate_umi(rng, rng.choice(by_tag[tag]))
            else:
                umi = rand_umi(rng)
            key = (tag, umi)
            if key in sr_map or key in used_keys:
                continue
            iso = weighted_choice(rng, isoforms, iso_weights)
            term_s, latent_3p = iso[-1]
            sr_map[key] = max(1, int(round(rng.expovariate(1.0 / 7.0))) + 1)
            fs_map[key] = sample_frag_start(rng, term_s, latent_3p, d_pref, cfg["fstart_sigma"], cfg["fstart_outlier"])

        sr_list = [(t, u, c) for (t, u), c in sr_map.items()]
        rng.shuffle(sr_list)
        short_reads[g] = tuple(sr_list)
        fragment_starts[g] = fs_map

        mol_weights = [m["depth"] for m in mols]
        gene_batch_auth_counts = [0, 0, 0, 0]
        for m in mols:
            for _copy in range(m["depth"]):
                ep = rng.randrange(4)
                gene_batch_auth_counts[ep] += 1
                clip = sample_clip(rng, cfg["batch_clip"][ep])
                rd = make_read(
                    rng, g, gene_ref, m["tag"], m["umi"], m["iso"],
                    clip, cfg["batch_err"][ep], cfg["indel_share"], cfg["end_err_mult"],
                    cfg["tail_err_mult"], cfg["p_pcr_umi"], cfg["p_shorten"]
                )
                batches[ep].append(rd)
                batch_truth[ep].append((g, m["tag"], m["umi"]))

        if len(mols) >= 2:
            for ep in range(4):
                n_rec = max(0, int(round(gene_batch_auth_counts[ep] * cfg["recomb_frac_batch"][ep])))
                for _ in range(n_rec):
                    donor_a = weighted_choice(rng, mols, mol_weights)
                    a_term_s, a_end = donor_a["iso"][-1]
                    if rng.random() < cfg["p_same_end_recomb"]:
                        cands = [
                            m for m in mols
                            if m is not donor_a and m["iso"][-1][0] == a_term_s and m["iso"][-1][1] != a_end
                        ]
                    else:
                        cands = [m for m in mols if m is not donor_a]
                    if not cands:
                        cands = [m for m in mols if m is not donor_a]
                    c_weights = [m["depth"] for m in cands]
                    donor_b = weighted_choice(rng, cands, c_weights)

                    clip = sample_clip(rng, cfg["batch_clip"][ep])
                    rd = make_read(
                        rng, g, gene_ref, donor_a["tag"], donor_a["umi"], donor_b["iso"],
                        clip, cfg["batch_err"][ep], cfg["indel_share"], cfg["end_err_mult"],
                        cfg["tail_err_mult"], cfg["p_pcr_umi"], cfg["p_shorten"]
                    )
                    batches[ep].append(rd)
                    batch_truth[ep].append(None)

    all_truth = []
    all_meta = []
    for ep in range(4):
        idx = list(range(len(batches[ep])))
        rng.shuffle(idx)
        batches[ep] = [batches[ep][i] for i in idx]
        batch_truth[ep] = [batch_truth[ep][i] for i in idx]
        for rd, tr in zip(batches[ep], batch_truth[ep]):
            g, blocks, _, _ = rd
            all_meta.append((g, len(blocks), blocks[-1][1] - blocks[0][0]))
            all_truth.append(tr)

    return {
        "whitelist": whitelist,
        "short_reads": short_reads,
        "fragment_starts": fragment_starts,
        "batches": batches,
        "truth": all_truth,
        "meta": all_meta,
    }


def generate_structural_probes():
    """Build deterministic structural & boundary edge probes per CONTRACT.md."""
    probes = []

    # 1. Single-read, single-batch, empty short_reads, fragment_starts=None
    rng = random.Random(90001)
    wl1 = ["ATCCTAGTGGTACA"]
    ref1 = make_gene_ref(rng)
    iso1 = ((100, 380), (900, 1250))
    rd1 = make_read(rng, 0, ref1, wl1[0], "ACATTAGGC", iso1, 0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, force_rc=False)
    probes.append({
        "name": "probe_single_read_minimal",
        "whitelist": wl1,
        "short_reads": {},
        "fragment_starts": None,
        "batches": [[rd1]],
    })

    # 2. Close tags (1-bp left diff + shared right seg), mixed orientations, negative/noncontiguous gene IDs, empty batch
    rng = random.Random(90002)
    base_t = "ACGTACGT" + "GGTACA"
    wl2 = [base_t, "TCGTACGT" + "GGTACA", "CCGTACGT" + "GGTACA", "TTAGCGTA" + "CGAATC"]
    ref2 = make_gene_ref(rng)
    iso2a = ((80, 340), (700, 1020), (1400, 1740))
    iso2b = ((80, 340), (1400, 1820))
    b0 = [
        make_read(rng, -23, ref2, wl2[0], "CGTACGTAG", iso2a, 0, 0.01, 0.2, 1.5, 2.0, 0.0, 0.2, force_rc=False),
        make_read(rng, -23, ref2, wl2[1], "CGTACGTCG", iso2b, 26, 0.01, 0.2, 1.5, 2.0, 0.0, 0.2, force_rc=True),
        make_read(rng, 4099, ref2, wl2[2], "TTAGCGAGA", iso2a, 8, 0.02, 0.2, 1.5, 2.0, 0.0, 0.3, force_rc=True),
    ]
    b1 = []  # Empty intermediate batch!
    b2 = [
        make_read(rng, -23, ref2, wl2[0], "CGTACGTAG", iso2a, 29, 0.01, 0.2, 1.5, 2.0, 0.0, 0.0, force_rc=True),
        make_read(rng, 0, ref2, wl2[3], "AACCGGTTC", iso2b, 4, 0.01, 0.2, 1.5, 2.0, 0.0, 0.0, force_rc=False),
    ]
    probes.append({
        "name": "probe_close_tags_neg_genes_empty_batch",
        "whitelist": wl2,
        "short_reads": {
            -23: ((wl2[0], "CGTACGTAG", 5), (wl2[1], "CGTACGTCG", 3)),
            999: ((wl2[3], "GGGGGGAAA", 7),),  # gene only in short_reads
        },
        "fragment_starts": None,
        "batches": [b0, b1, b2],
    })

    # 3. Fully corrupted window pair (arbitrary random bases & qualities 5..23)
    rng = random.Random(90003)
    wl3 = make_whitelist(rng, 16)
    corrupt_reads = []
    for k in range(8):
        s240 = rand_dna(rng, 240)
        q240 = [rng.randint(5, 23) for _ in range(240)]
        corrupt_reads.append((7, [[100, 400], [900, 1250]], s240, q240))
    probes.append({
        "name": "probe_fully_corrupted_window",
        "whitelist": wl3,
        "short_reads": {7: ((wl3[0], "ACGTACGAA", 4),)},
        "fragment_starts": {7: {(wl3[0], "ACGTACGAA"): 1140}},
        "batches": [corrupt_reads[:4], corrupt_reads[4:]],
    })

    # 4. Maximum whitelist size (128 tags) across 4 batches with missing genes
    rng = random.Random(90004)
    wl4 = make_whitelist(rng, 128)
    assert len(wl4) == 128 and len(set(wl4)) == 128
    ref4 = make_gene_ref(rng)
    iso4 = make_gene_isoforms(rng)
    sr4 = {
        -5: tuple((wl4[i], rand_umi(rng), i + 1) for i in range(12)),
        12: tuple((wl4[i + 20], rand_umi(rng), 3) for i in range(8)),
        777: ((wl4[127], "ACTAGCTGA", 9),),  # absent from long reads
    }
    fs4 = {
        -5: {(t, u): iso4[0][-1][1] - 95 for t, u, _ in sr4[-5]},
        12: {(t, u): iso4[1][-1][1] - 110 for t, u, _ in sr4[12]},
        777: {(wl4[127], "ACTAGCTGA"): 1500},
    }
    b4 = [[], [], [], []]
    for ep in range(4):
        for j in range(6):
            t, u, _ = sr4[-5][j % len(sr4[-5])]
            b4[ep].append(make_read(rng, -5, ref4, t, u, iso4[0], ep * 7, 0.015, 0.2, 1.8, 2.2, 0.0, 0.3))
        if ep in (1, 3):
            # Gene 88 absent from short_reads and absent from batches 0, 2
            b4[ep].append(make_read(rng, 88, ref4, wl4[100 + ep], rand_umi(rng), iso4[2], 10, 0.01, 0.2, 1.5, 2.0, 0.0, 0.0))
    probes.append({
        "name": "probe_max_whitelist_128_missing_genes",
        "whitelist": wl4,
        "short_reads": sr4,
        "fragment_starts": fs4,
        "batches": b4,
    })

    return probes


def generate_causal_probe_pair():
    """Two panels sharing identical (whitelist, short_reads, fragment_starts, batch_0) but diverging in batches 1..3."""
    p_a = generate_panel("wash", 910001)
    p_b = generate_panel("reload", 910002)
    # Graft p_a's whitelist/short_reads/fragment_starts/batch_0 onto a panel with different future batches
    rng = random.Random(910003)
    wl = list(p_a["whitelist"])
    ref = make_gene_ref(rng)
    iso = make_gene_isoforms(rng)
    alt_future = [[], [], []]
    for idx in range(3):
        for _ in range(25):
            g = rng.choice(list(p_a["short_reads"].keys()))
            t = rng.choice(wl)
            u = rand_umi(rng)
            alt_future[idx].append(make_read(rng, g, ref, t, u, rng.choice(iso), rng.randint(0, 29), 0.02, 0.2, 2.0, 2.0, 0.0, 0.3))
    p_diverged = {
        "whitelist": p_a["whitelist"],
        "short_reads": p_a["short_reads"],
        "fragment_starts": p_a["fragment_starts"],
        "batches": [p_a["batches"][0]] + alt_future,
    }
    return p_a, p_diverged


def rep_rank(meta_tuple, read_id):
    _, n_ex, span = meta_tuple
    return (n_ex, span, -read_id)


def is_valid_umi(u) -> bool:
    return (
        type(u) is str
        and len(u) == 9
        and all(c in BASES for c in u[:7])
        and u[7] in NON_T
        and u[8] in NON_T
    )


def validate_batch_output(out, batch_reads, batch_offset, whitelist_set):
    """Enforce every CONTRACT.md output invariant on one committed batch."""
    if not isinstance(out, list):
        return f"push() returned {type(out).__name__}, expected list"

    n_batch = len(batch_reads)
    lo_id = batch_offset
    hi_id = batch_offset + n_batch
    seen_reads = set()
    seen_keys_per_gene = defaultdict(set)

    for entry in out:
        if not isinstance(entry, tuple) or len(entry) != 3:
            return f"invalid output tuple structure: {type(entry).__name__}"
        rep_id, key, member_ids = entry
        if type(rep_id) is not int:
            return f"rep_id must be built-in int, got {type(rep_id).__name__}"
        if not isinstance(key, tuple) or len(key) != 2:
            return f"family key must be 2-tuple, got {type(key).__name__}"
        tag, umi = key
        if type(tag) is not str or type(umi) is not str:
            return f"family key elements must be built-in str, got ({type(tag).__name__}, {type(umi).__name__})"
        if tag not in whitelist_set:
            return f"reported tag not in whitelist: {tag!r}"
        if not is_valid_umi(umi):
            return f"reported UMI violates format: {umi!r}"
        if not isinstance(member_ids, list) or not member_ids:
            return "family member list must be non-empty list"

        prev_rid = -1
        fam_gene = None
        best_rid = None
        best_key = None
        for rid in member_ids:
            if type(rid) is not int:
                return f"member read_id must be int, got {type(rid).__name__}"
            if rid < lo_id or rid >= hi_id:
                return f"read_id {rid} outside current batch [{lo_id}, {hi_id})"
            if rid <= prev_rid:
                return f"member read_ids not strictly increasing: {member_ids}"
            prev_rid = rid
            if rid in seen_reads:
                return f"duplicate read_id {rid} across families in batch"
            seen_reads.add(rid)

            g, blocks, _, _ = batch_reads[rid - lo_id]
            if fam_gene is None:
                fam_gene = g
            elif g != fam_gene:
                return f"family mixes genes {fam_gene} and {g}"

            rk = (len(blocks), blocks[-1][1] - blocks[0][0], -rid)
            if best_key is None or rk > best_key:
                best_key = rk
                best_rid = rid

        if key in seen_keys_per_gene[fam_gene]:
            return f"duplicate key {key} within gene {fam_gene} in same batch"
        seen_keys_per_gene[fam_gene].add(key)

        if rep_id != best_rid:
            return f"representative mismatch: got {rep_id}, expected {best_rid}"

    return None


def score_panel(panel, batch_outputs):
    """Exact CONTRACT.md panel scoring (binary64, successive J(i) sum from 0.0)."""
    truth = panel["truth"]
    meta = panel["meta"]

    true_fams = defaultdict(set)
    auth_ids = []
    recomb_ids = set()
    for rid, tr in enumerate(truth):
        if tr is None:
            recomb_ids.add(rid)
        else:
            auth_ids.append(rid)
            true_fams[tr].add(rid)

    N = len(auth_ids)
    C = len(recomb_ids)
    T = set(true_fams.keys())
    M = len(T)
    assert N > 0 and C > 0 and M > 0

    R = set()
    for tup, rids in true_fams.items():
        best_rid = max(rids, key=lambda r: rep_rank(meta[r], r))
        R.add((tup, best_rid))

    pred_fams = defaultdict(set)
    pred_best_rep = {}
    read_to_pred = {}

    for out in batch_outputs:
        for rep_id, (tag, umi), member_ids in out:
            g = meta[member_ids[0]][0]
            tup = (g, tag, umi)
            for rid in member_ids:
                pred_fams[tup].add(rid)
                read_to_pred[rid] = tup
            if tup not in pred_best_rep or rep_rank(meta[rep_id], rep_id) > rep_rank(meta[pred_best_rep[tup]], pred_best_rep[tup]):
                pred_best_rep[tup] = rep_id

    H = set(pred_fams.keys())
    S = {(tup, rep) for tup, rep in pred_best_rep.items()}

    wrong_or_omitted = 0
    for rid in auth_ids:
        pred_tup = read_to_pred.get(rid)
        if pred_tup is None or pred_tup[1] != truth[rid][1]:
            wrong_or_omitted += 1
    spatial = wrong_or_omitted / N

    j_sum = 0.0
    for rid in auth_ids:
        a_set = true_fams[truth[rid]]
        pred_tup = read_to_pred.get(rid)
        if pred_tup is None:
            j_val = 0.0
        else:
            b_set = pred_fams[pred_tup]
            j_val = len(a_set & b_set) / len(a_set | b_set)
        j_sum += j_val
    family = 1.0 - (j_sum / N)

    phantom = len(H - T) / M
    lost_rep = len(R - S) / M
    escaped = sum(1 for rid in recomb_ids if rid in read_to_pred)
    escape = escaped / C

    return {
        "spatial": spatial,
        "family": family,
        "phantom": phantom,
        "lost_rep": lost_rep,
        "escape": escape,
        "N": N,
        "C": C,
        "M": M,
    }

# Independent library preparations. Cross each with all acquisition schedules.
PREPARATIONS = {
    "fstart_sigma": (1.25, .85, .90),
    "fstart_outlier": (1.15, 1., .85),
    "p_sr_dropout": (.85, 1.25, .90),
    "isoform_conc": (1.10, 1.10, .80),
    "p_neighbor_umi": (.90, .90, 1.20),
}
PREP_SEEDS = {'wash': 19625737143103320, 'burst': 12988791191286901, 'crowd': 18659777558386963, 'reload': 38482490289421142}
COMBINED_LIMITS = {
    "wash": [
        0.022211,
        0.049863,
        0.030554,
        0.069998,
        0.154519
    ],
    "burst": [
        0.024416,
        0.064112,
        0.053481,
        0.080694,
        0.182569
    ],
    "crowd": [
        0.030309,
        0.098437,
        0.067676,
        0.131243,
        0.288435
    ],
    "reload": [
        0.027607,
        0.066193,
        0.063099,
        0.093804,
        0.194836
    ],
    "pooled": [
        0.025273,
        0.065064,
        0.049892,
        0.089308,
        0.190587
    ]
}
