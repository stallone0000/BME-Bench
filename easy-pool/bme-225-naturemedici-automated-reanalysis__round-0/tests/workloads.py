"""Independent hidden workload generator and reference contract evaluator."""
from __future__ import annotations

import numpy as np

# 10 distinct biomedical stress cohorts (1760 independent synthetic blocks each = 17,600 blocks)
COHORT_SPECS = [
    # 0: Sparse parental reads + multi-hop multi-site fragment bridging
    dict(
        name='C0_sparse_parent_bridge',
        seed=91042101,
        n_range=(14, 30),
        p_affected=0.35,
        p_conf=0.015,
        dn_range=(0.02, 0.09),
        p_phase=0.105,
        cand_par_miss=0.765,
        cand_par_depth=(1, 5),
        mark_par_miss=0.82,
        mark_par_depth=(1, 4),
        sib_miss=0.34,
        sib_depth=(2, 7),
        bias_range=(0.28, 0.66),
        err_range=(0.015, 0.055),
        frag_density=1.60,
        frag_min_k=3,
        junk_range=(0.135, 0.35),
        flip_range=(0.04, 0.155),
        n_cand_range=(3, 7),
        n_rounds_range=(2, 5),
    ),
    # 1: High-noise junk & flip multi-site fragments (stresses exact mixture likelihood)
    dict(
        name='C1_high_noise_fragments',
        seed=91042102,
        n_range=(12, 28),
        p_affected=0.35,
        p_conf=0.015,
        dn_range=(0.02, 0.10),
        p_phase=0.085,
        cand_par_miss=0.73,
        cand_par_depth=(1, 5),
        mark_par_miss=0.745,
        mark_par_depth=(1, 4),
        sib_miss=0.35,
        sib_depth=(2, 7),
        bias_range=(0.28, 0.68),
        err_range=(0.015, 0.06),
        frag_density=1.88,
        frag_min_k=3,
        junk_range=(0.195, 0.445),
        flip_range=(0.056, 0.210),
        n_cand_range=(3, 7),
        n_rounds_range=(2, 4),
    ),
    # 2: Sibling-marker coupling (very sparse parents at candidates; flanking markers + sib reads anchor S_M, S_F -> Z)
    dict(
        name='C2_sibling_marker_coupling',
        seed=91042103,
        n_range=(22, 48),
        p_affected=0.45,
        p_conf=0.01,
        dn_range=(0.01, 0.07),
        p_phase=0.065,
        cand_par_miss=0.91,
        cand_par_depth=(1, 3),
        mark_par_miss=0.64,
        mark_par_depth=(1, 5),
        sib_miss=0.10,
        sib_depth=(3, 10),
        bias_range=(0.30, 0.65),
        err_range=(0.012, 0.05),
        frag_density=1.18,
        frag_min_k=3,
        junk_range=(0.125, 0.345),
        flip_range=(0.04, 0.155),
        n_cand_range=(3, 6),
        n_rounds_range=(2, 4),
    ),
    # 3: Elevated de novo + mostly unaffected siblings (stresses D_i, D_j concordance coupling)
    dict(
        name='C3_elevated_denovo_unaffected',
        seed=91042104,
        n_range=(12, 26),
        p_affected=0.10,
        p_conf=0.01,
        dn_range=(0.14, 0.20),
        p_phase=0.105,
        cand_par_miss=0.60,
        cand_par_depth=(1, 5),
        mark_par_miss=0.67,
        mark_par_depth=(1, 5),
        sib_miss=0.58,
        sib_depth=(1, 5),
        bias_range=(0.28, 0.66),
        err_range=(0.015, 0.055),
        frag_density=1.52,
        frag_min_k=3,
        junk_range=(0.125, 0.345),
        flip_range=(0.04, 0.155),
        n_cand_range=(3, 7),
        n_rounds_range=(2, 5),
    ),
    # 4: Affected sibling recessive segregation stress
    dict(
        name='C4_affected_sib_segregation',
        seed=91042105,
        n_range=(16, 38),
        p_affected=0.88,
        p_conf=0.015,
        dn_range=(0.05, 0.18),
        p_phase=0.105,
        cand_par_miss=0.76,
        cand_par_depth=(1, 4),
        mark_par_miss=0.72,
        mark_par_depth=(1, 5),
        sib_miss=0.28,
        sib_depth=(2, 8),
        bias_range=(0.28, 0.66),
        err_range=(0.015, 0.055),
        frag_density=1.54,
        frag_min_k=3,
        junk_range=(0.125, 0.345),
        flip_range=(0.04, 0.155),
        n_cand_range=(3, 6),
        n_rounds_range=(2, 4),
    ),
    # 5: Long gene blocks (N=30..56) with distant qualifying pairs linked by fragment chains
    dict(
        name='C5_long_block_distant_pairs',
        seed=91042106,
        n_range=(30, 56),
        p_affected=0.40,
        p_conf=0.015,
        dn_range=(0.02, 0.09),
        p_phase=0.105,
        cand_par_miss=0.785,
        cand_par_depth=(1, 4),
        mark_par_miss=0.84,
        mark_par_depth=(1, 4),
        sib_miss=0.31,
        sib_depth=(2, 7),
        bias_range=(0.28, 0.66),
        err_range=(0.015, 0.055),
        frag_density=1.65,
        frag_min_k=3,
        junk_range=(0.135, 0.35),
        flip_range=(0.04, 0.155),
        n_cand_range=(3, 6),
        n_rounds_range=(2, 5),
    ),
    # 6: Severe allelic bias & elevated sequencing error
    dict(
        name='C6_allelic_bias_high_error',
        seed=91042107,
        n_range=(12, 28),
        p_affected=0.42,
        p_conf=0.015,
        dn_range=(0.03, 0.11),
        p_phase=0.105,
        cand_par_miss=0.59,
        cand_par_depth=(1, 6),
        mark_par_miss=0.70,
        mark_par_depth=(1, 5),
        sib_miss=0.29,
        sib_depth=(2, 8),
        bias_range=(0.18, 0.82),
        err_range=(0.04, 0.15),
        frag_density=1.56,
        frag_min_k=3,
        junk_range=(0.145, 0.37),
        flip_range=(0.048, 0.165),
        n_cand_range=(3, 7),
        n_rounds_range=(2, 4),
    ),
    # 7: Rich phase-set + confirmation propagation mix
    dict(
        name='C7_phase_set_confirmation',
        seed=91042108,
        n_range=(14, 34),
        p_affected=0.42,
        p_conf=0.04,
        dn_range=(0.02, 0.10),
        p_phase=0.27,
        cand_par_miss=0.815,
        cand_par_depth=(1, 4),
        mark_par_miss=0.84,
        mark_par_depth=(1, 4),
        sib_miss=0.22,
        sib_depth=(2, 8),
        bias_range=(0.28, 0.66),
        err_range=(0.015, 0.055),
        frag_density=1.35,
        frag_min_k=3,
        junk_range=(0.145, 0.37),
        flip_range=(0.04, 0.165),
        n_cand_range=(4, 8),
        n_rounds_range=(2, 5),
    ),
    # 8: Longitudinal 4-5 round reanalysis trajectory stress
    dict(
        name='C8_longitudinal_reanalysis',
        seed=91042109,
        n_range=(14, 32),
        p_affected=0.38,
        p_conf=0.02,
        dn_range=(0.03, 0.12),
        p_phase=0.125,
        cand_par_miss=0.74,
        cand_par_depth=(1, 4),
        mark_par_miss=0.80,
        mark_par_depth=(1, 4),
        sib_miss=0.29,
        sib_depth=(2, 7),
        bias_range=(0.26, 0.70),
        err_range=(0.018, 0.065),
        frag_density=1.55,
        frag_min_k=3,
        junk_range=(0.135, 0.35),
        flip_range=(0.04, 0.155),
        n_cand_range=(4, 8),
        n_rounds_range=(4, 5),
    ),
    # 9: Full coupled multi-mechanism hard stress
    dict(
        name='C9_coupled_multi_mechanism',
        seed=91042110,
        n_range=(20, 56),
        p_affected=0.42,
        p_conf=0.015,
        dn_range=(0.05, 0.18),
        p_phase=0.125,
        cand_par_miss=0.795,
        cand_par_depth=(1, 4),
        mark_par_miss=0.74,
        mark_par_depth=(1, 5),
        sib_miss=0.20,
        sib_depth=(2, 8),
        bias_range=(0.22, 0.78),
        err_range=(0.022, 0.10),
        frag_density=1.54,
        frag_min_k=3,
        junk_range=(0.145, 0.385),
        flip_range=(0.046, 0.170),
        n_cand_range=(3, 7),
        n_rounds_range=(3, 5),
    ),
]


def _make_csq(rng: np.random.Generator, gene: str, role: str) -> list[dict]:
    other_gene = f"G_ALT_{int(rng.integers(1, 60))}"
    if role == 'high':
        tok = str(rng.choice(['stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor']))
        if rng.random() < 0.30:
            tok = f"missense_variant&{tok}"
        biotype = 'protein_coding' if rng.random() < 0.85 else 'snRNA'
        if rng.random() < 0.15:
            return [{'gene_id': gene, 'biotype': 'lncRNA', 'mane_id': 'NM_001234.5', 'consequence': tok}]
        return [{'gene_id': gene, 'biotype': biotype, 'consequence': tok}]
    if role == 'support':
        am = round(float(rng.uniform(0.85, 0.99)), 4)
        return [{'gene_id': gene, 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': am}]
    if role == 'both':
        tok = str(rng.choice(['stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor']))
        am = round(float(rng.uniform(0.85, 0.99)), 4)
        return [
            {'gene_id': gene, 'biotype': 'protein_coding', 'consequence': tok, 'am_pathogenicity': am},
            {'gene_id': other_gene, 'biotype': 'protein_coding', 'consequence': 'synonymous_variant'},
        ]
    # Marker / filtered site
    u = rng.random()
    if u < 0.35:
        return [{'gene_id': other_gene, 'biotype': 'protein_coding', 'consequence': 'stop_gained'}]
    if u < 0.70:
        return [{'gene_id': gene, 'biotype': 'nonsense_mediated_decay', 'consequence': 'frameshift'}]
    am = round(float(rng.uniform(0.05, 0.84)), 4)
    return [{'gene_id': gene, 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': am}]


def generate_block(rng: np.random.Generator, spec: dict, block_idx: int) -> tuple[dict, dict]:
    """Sample one independent synthetic family block strictly from the CONTRACT generative model."""
    n = int(rng.integers(spec['n_range'][0], spec['n_range'][1] + 1))
    chrom = str(int(rng.integers(1, 23)))
    gene = f"G{block_idx:04d}"
    affected = bool(rng.random() < spec['p_affected'])

    # Latent Mendelian & transmission state (exact prior, zero selection bias)
    sm = int(rng.integers(0, 2))
    sf = int(rng.integers(0, 2))
    z_true = rng.integers(0, 2, size=n).tolist()

    # Confirmation availability is independent of Z; confirmed sites exclude de novo (no informative missingness)
    conf_flags = rng.random(n) < spec['p_conf']
    dn_rates = rng.uniform(spec['dn_range'][0], spec['dn_range'][1], size=n)
    d_true = [0 if conf_flags[i] else int(rng.random() < dn_rates[i]) for i in range(n)]
    confs = [('M' if z_true[i] == 0 else 'F') if conf_flags[i] else '' for i in range(n)]

    # Phase sets spanning at most 6 index steps, availability independent of Z
    phases: list[list[int] | None] = [None] * n
    sid = 1
    idx = 0
    while idx < n - 1:
        if rng.random() < spec['p_phase']:
            end = min(n - 1, idx + int(rng.integers(1, 7)))
            members = [idx] + [u for u in range(idx + 1, end + 1) if rng.random() < 0.55]
            if len(members) >= 2:
                orient = int(rng.integers(0, 2))
                for u in members:
                    phases[u] = [sid, int(z_true[u] ^ orient)]
                sid += 1
                idx = end + 1
                continue
        idx += 1

    # Candidate positions independent of latent truth
    n_cand = min(n, int(rng.integers(spec['n_cand_range'][0], spec['n_cand_range'][1] + 1)))
    if spec['name'] == 'C5_long_block_distant_pairs' and n >= 20:
        left = rng.choice(np.arange(0, n // 3), size=max(1, n_cand // 2), replace=False).tolist()
        right = rng.choice(np.arange((2 * n) // 3, n), size=n_cand - len(left), replace=False).tolist()
        cand_set = set(left + right)
    else:
        cand_set = set(rng.choice(np.arange(n), size=n_cand, replace=False).tolist())

    steps = rng.integers(15, 450, size=n)
    positions = np.cumsum(steps).tolist()

    sites = []
    for i in range(n):
        is_cand = i in cand_set
        b = float(rng.uniform(spec['bias_range'][0], spec['bias_range'][1]))
        e = float(rng.uniform(spec['err_range'][0], spec['err_range'][1]))
        if e >= b - 0.05:
            e = min(e, max(0.005, b * 0.35))
        b = round(b, 6)
        e = round(e, 6)

        gm = 1 if (d_true[i] == 0 and z_true[i] == 0) else 0
        gf = 1 if (d_true[i] == 0 and z_true[i] == 1) else 0
        gb = (sm if z_true[i] == 0 else sf) if d_true[i] == 0 else 0

        pmiss = spec['cand_par_miss'] if is_cand else spec['mark_par_miss']
        pd_lo, pd_hi = spec['cand_par_depth'] if is_cand else spec['mark_par_depth']
        reads = []
        for idx_p, g in enumerate((gm, gf, gb)):
            if idx_p < 2:
                d = 0 if (rng.random() < pmiss) else int(rng.integers(pd_lo, pd_hi + 1))
            else:
                d = 0 if (rng.random() < spec['sib_miss']) else int(rng.integers(spec['sib_depth'][0], spec['sib_depth'][1] + 1))
            k = int(rng.binomial(d, b if g else e)) if d > 0 else 0
            reads.append([d, k])

        if is_cand:
            role = str(rng.choice(['high', 'support', 'both'], p=[0.45, 0.35, 0.20]))
            af = None if rng.random() < 0.20 else round(float(rng.uniform(0.0, 0.009)), 6)
            ac = int(rng.integers(1, 5))
            cohort_af = round(float(rng.uniform(0.0005, 0.025)), 6)
        else:
            role = 'marker'
            af = round(float(rng.uniform(0.02, 0.45)), 6) if rng.random() < 0.60 else round(float(rng.uniform(0.0, 0.008)), 6)
            ac = int(rng.integers(5, 80))
            cohort_af = round(float(rng.uniform(0.04, 0.40)), 6)

        sites.append(dict(
            pos=int(positions[i]),
            af=af,
            AC=ac,
            AF=cohort_af,
            phase=phases[i],
            confirmed=confs[i],
            dn=round(float(dn_rates[i]), 6),
            reads=reads,
            bias=b,
            error=e,
            csq=_make_csq(rng, gene, role),
        ))

    # Fragments: 2-7 ascending indices, last - first <= 6, exact junk/copy/flip generative model
    frags = []
    n_frags = int(round(n * spec['frag_density']))
    min_k = spec.get('frag_min_k', 2)
    for _ in range(n_frags):
        if n < 2:
            break
        start = int(rng.integers(0, n - 1))
        max_end = min(n - 1, start + 6)
        span_len = max_end - start + 1
        lo_k = min(min_k, span_len)
        k_cov = int(rng.integers(lo_k, min(7, span_len) + 1))
        covered = sorted(rng.choice(np.arange(start, max_end + 1), size=k_cov, replace=False).tolist())
        junk = round(float(rng.uniform(spec['junk_range'][0], spec['junk_range'][1])), 6)
        is_junk = rng.random() < junk
        copy = int(rng.integers(0, 2))
        calls = []
        for u in covered:
            fl = round(float(rng.uniform(spec['flip_range'][0], spec['flip_range'][1])), 6)
            if is_junk:
                bit = int(rng.integers(0, 2))
            else:
                true_bit = z_true[u] if copy == 1 else (1 - z_true[u])
                bit = (1 - true_bit) if (rng.random() < fl) else true_bit
            calls.append([int(u), int(bit), fl])
        frags.append([junk, calls])

    # 1-5 chronological rounds independent of latent genotypes
    n_rounds = int(rng.integers(spec['n_rounds_range'][0], spec['n_rounds_range'][1] + 1))
    rounds = []
    greens = [bool(rng.random() < 0.78) for _ in range(n_rounds)]
    if not any(greens):
        greens[int(rng.integers(0, n_rounds))] = True
    for _ in range(n_rounds):
        ratings = []
        for i in range(n):
            if i in cand_set:
                u = rng.random()
                if u < 0.55:
                    ratings.append(['Unknown', int(rng.integers(0, 4)) if rng.random() < 0.15 else 0])
                elif u < 0.85:
                    lbl = 'Pathogenic' if rng.random() < 0.55 else 'Likely Pathogenic'
                    stars = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.40, 0.30, 0.15]))
                    ratings.append([lbl, stars])
                else:
                    lbl = 'Benign' if rng.random() < 0.5 else 'Likely benign'
                    stars = int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
                    ratings.append([lbl, stars])
            else:
                if rng.random() < 0.15:
                    ratings.append(['Benign', int(rng.integers(1, 3))])
                else:
                    ratings.append(['Unknown', 0])
        rounds.append(dict(green=greens[_], ratings=ratings))

    case = dict(chrom=chrom, gene=gene, affected=affected, sites=sites, fragments=frags, rounds=rounds)
    truth = dict(z=z_true, d=d_true, sm=sm, sf=sf, affected=affected)
    return case, truth


def generate_cohort(spec: dict, n_blocks: int = 1760) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(spec['seed'])
    cases = []
    truths = []
    for b_idx in range(n_blocks):
        c, t = generate_block(rng, spec, b_idx)
        cases.append(c)
        truths.append(t)
    return cases, truths


def build_boundary_probe_suite() -> list[tuple[str, dict, dict]]:
    """Build deterministic edge-case, longitudinal-history, causality, and invariant probes."""
    probes: list[tuple[str, dict, dict]] = []

    def mk_site(pos, csq_type='high', af=0.001, ac=1, caf=0.002, phase=None, conf='',
                dn=0.01, reads=None, bias=0.5, error=0.01, gene='G_PROBE'):
        if reads is None:
            reads = [[0, 0], [0, 0], [0, 0]]
        if csq_type == 'high':
            csq = [{'gene_id': gene, 'biotype': 'protein_coding', 'consequence': 'frameshift'}]
        elif csq_type == 'support':
            csq = [{'gene_id': gene, 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': 0.90}]
        elif csq_type == 'both':
            csq = [{'gene_id': gene, 'biotype': 'snRNA', 'consequence': 'stop_gained&missense_variant', 'am_pathogenicity': 0.95}]
        elif csq_type == 'nm_rescue':
            csq = [{'gene_id': gene, 'biotype': 'lncRNA', 'mane_id': 'NM_999.1', 'consequence': 'splice_donor'}]
        else:
            csq = [{'gene_id': gene, 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': 0.40}]
        return dict(pos=pos, af=af, AC=ac, AF=caf, phase=phase, confirmed=conf, dn=dn,
                    reads=reads, bias=bias, error=error, csq=csq)

    # Probe 1: Minimum size N=2, zero reads everywhere, no pairs (both support-only bit=1 -> no bit 2 or 4!)
    c1 = dict(
        chrom='1', gene='G_PROBE', affected=False,
        sites=[mk_site(100, 'support'), mk_site(200, 'support')],
        fragments=[],
        rounds=[dict(green=True, ratings=[['Unknown', 0], ['Unknown', 0]])],
    )
    probes.append(('min_n2_empty_pairs_bit1_only', c1, {'expect_empty_pairs': True, 'exact_origin': [0.5, 0.5]}))

    # Probe 2: N=2, zero reads everywhere, qualifying pair -> exact analytic origin=0.5, p=0.5, q=0.375 (affected=False, dn=0)
    c2 = dict(
        chrom='2', gene='G_PROBE', affected=False,
        sites=[mk_site(100, 'high', dn=0.0), mk_site(200, 'support', dn=0.0)],
        fragments=[],
        rounds=[dict(green=True, ratings=[['Unknown', 0], ['Unknown', 0]])],
    )
    probes.append(('min_n2_zero_reads_unaffected_dn0', c2, {'exact_origin': [0.5, 0.5], 'exact_scores': [[0.5, 0.375]]}))

    # Probe 3: N=2, zero reads everywhere, affected=True, dn=0.2 -> p=0.5, q = 0.5 * 0.25 * 0.8 * 0.8 = 0.08
    c3 = dict(
        chrom='3', gene='G_PROBE', affected=True,
        sites=[mk_site(100, 'high', dn=0.2), mk_site(200, 'high', dn=0.2)],
        fragments=[],
        rounds=[dict(green=True, ratings=[['Unknown', 0], ['Unknown', 0]])],
    )
    probes.append(('min_n2_zero_reads_affected_dn02', c3, {'exact_origin': [0.5, 0.5], 'exact_scores': [[0.5, 0.08]]}))

    # Probe 4: Phase-propagated confirmed origins + verified cis exclusion + verified opposite trans (p=1) + common confirmed parent exclusion
    # Sites:
    #   0: confirmed M, phase [10, 0] -> Z0=0 (exact)
    #   1: unconfirmed, phase [10, 1] -> Z1=1 (exact via phase propagation!), opposite side of set 10 -> (0,1) verified trans (p=1)
    #   2: unconfirmed, phase [10, 0] -> Z2=0 (exact via phase propagation!), same side as 0 -> (0,2) verified cis (excluded by partners!)
    #   3: confirmed M, phase None -> Z3=0 (exact), common confirmed M with site 0 -> (0,3) excluded by partners!
    c4 = dict(
        chrom='4', gene='G_PROBE', affected=True,
        sites=[
            mk_site(100, 'high', phase=[10, 0], conf='M', dn=0.1),
            mk_site(200, 'high', phase=[10, 1], conf='', dn=0.1),
            mk_site(300, 'high', phase=[10, 0], conf='', dn=0.1),
            mk_site(400, 'high', phase=None, conf='M', dn=0.1),
        ],
        fragments=[],
        rounds=[dict(green=True, ratings=[['Unknown', 0]] * 4)],
    )
    probes.append(('phase_propagation_and_partner_exclusions', c4, {'exact_origin': [0.0, 1.0, 0.0, 0.0]}))

    # Probe 5: Exhaustive 5-round longitudinal history torture test:
    # - Round 0: green=False, site 0 Pathogenic 2 stars, site 1 high -> MUST NOT emit and MUST NOT record history!
    # - Round 1: green=True, site 0 Unknown 3 stars (bit=2, NO bit 4 -> star strength MUST be 0!), site 1 support -> first qual -> EMIT [1,0,1]
    # - Round 2: green=True, site 0 Pathogenic 1 star (bit=6, star=1), site 1 Benign 1 star (mask=0) -> NOT qualifying -> MUST NOT emit and MUST NOT record site 0's bit 4 / star 1!
    # - Round 3: green=True, site 0 Pathogenic 1 star (bit=6, star=1), site 1 support -> qualifying, unseen bit 4 + new star 1 at site 0 -> EMIT [3,0,1]
    # - Round 4: green=True, site 0 Likely Pathogenic 1 star (text change alone!), site 1 support -> MUST NOT emit!
    c5 = dict(
        chrom='5', gene='G_PROBE', affected=False,
        sites=[
            mk_site(100, 'high', af=0.05, ac=10, caf=0.05),  # fails freq filters unless pathogenic_flag!
            mk_site(200, 'support', af=None, ac=2, caf=0.01),
            mk_site(300, 'high', af=0.002, ac=1, caf=0.01),
        ],
        fragments=[[0.0, [[0, 1, 0.0], [1, 0, 0.0]]]],
        rounds=[
            dict(green=False, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0]]),
            dict(green=True, ratings=[['Unknown', 3], ['Unknown', 0], ['Unknown', 3]]),
            dict(green=True, ratings=[['Pathogenic', 1], ['Benign', 1], ['Pathogenic', 2]]),
            dict(green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Likely Pathogenic', 2]]),
            dict(green=True, ratings=[['Likely Pathogenic', 1], ['Unknown', 0], ['Pathogenic', 2]]),
        ],
    )
    probes.append(('longitudinal_5round_history_rules', c5, {}))

    # Probe 6: Loss, reinstatement, approval gap, star upgrade 1 -> 3 -> 2 -> 3, simultaneous gains, per-pair independent history
    c6 = dict(
        chrom='6', gene='G_PROBE', affected=False,
        sites=[
            mk_site(100, 'high'),
            mk_site(200, 'support'),
            mk_site(300, 'nm_rescue'),
        ],
        fragments=[[0.49, [[0, 1, 0.49], [2, 0, 0.49]]]],
        rounds=[
            # t=0: (0,1) qualifies (m0=6 star 2, m1=1 star 0); (0,2) qualifies (m0=6 star 2, m2=2); (1,2) qualifies (m1=1, m2=2)
            dict(green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0]]),
            # t=1: approval gap (green=False) with site 0 upgraded to 3 stars -> ignored!
            dict(green=False, ratings=[['Pathogenic', 3], ['Pathogenic', 2], ['Pathogenic', 1]]),
            # t=2: loss of bit 4 on site 0 (m0=2), site 1 Benign 1 star (m1=0 so (0,1) and (1,2) non-qualifying), site 2 Pathogenic 1 star (m2=6) -> ONLY (0,2) gains bit 4 + star 1 -> EMIT [2,0,2]
            dict(green=True, ratings=[['Unknown', 0], ['Benign', 1], ['Pathogenic', 1]]),
            # t=3: reinstatement of bit 4 on site 0 at 2 stars (NOT new for (0,1) or (0,2)!), site 1 reinstated (NOT new for (0,1)!), site 2 stays 1 star -> ONLY (1,2) sees site 2's bit 4/star 1 for FIRST time -> EMIT [3,1,2]
            dict(green=True, ratings=[['Likely Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1]]),
            # t=4: simultaneous gains: site 0 -> 3 stars AND site 1 -> Pathogenic 2 stars -> ONE event each for (0,1), (0,2), (1,2)
            dict(green=True, ratings=[['Pathogenic', 3], ['Pathogenic', 2], ['Pathogenic', 1]]),
        ],
    )
    probes.append(('loss_reinstatement_gap_per_pair_history', c6, {}))

    # Probe 7 & 8: Strict causality (zero-lookahead) pair: identical rounds 0..1, divergent rounds 2..3
    base_sites = [mk_site(100, 'high'), mk_site(200, 'support'), mk_site(300, 'both')]
    r0 = dict(green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]])
    r1 = dict(green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1]])
    c7 = dict(
        chrom='7', gene='G_PROBE', affected=False, sites=base_sites, fragments=[],
        rounds=[r0, r1, dict(green=True, ratings=[['Benign', 2], ['Benign', 2], ['Benign', 2]])],
    )
    c8 = dict(
        chrom='7', gene='G_PROBE', affected=False, sites=base_sites, fragments=[],
        rounds=[r0, r1, dict(green=False, ratings=[['Pathogenic', 3], ['Pathogenic', 3], ['Pathogenic', 3]]),
                dict(green=True, ratings=[['Pathogenic', 3], ['Pathogenic', 3], ['Pathogenic', 3]])],
    )
    probes.append(('causality_prefix_a', c7, {'causality_group': 'cg1', 'prefix_len': 2}))
    probes.append(('causality_prefix_b', c8, {'causality_group': 'cg1', 'prefix_len': 2}))

    # Probe 9: Maximum size N=56 with full-span-6 fragments, phase sets, confirmed anchor at 0 and 55, extreme depths/rates
    rng_max = np.random.default_rng(777777)
    n56 = 56
    z56 = [i % 2 for i in range(n56)]
    sites56 = []
    for i in range(n56):
        conf = 'M' if i == 0 else ('F' if i == 55 else '')
        ph = [1, z56[i]] if i in (0, 6) else ([2, z56[i] ^ 1] if i in (25, 31) else None)
        gm = 1 if z56[i] == 0 else 0
        gf = 1 if z56[i] == 1 else 0
        reads = [[4, 2 if gm else 0], [4, 2 if gf else 0], [6, 3 if gm else 0]] if (i % 4 == 0) else [[0, 0], [0, 0], [0, 0]]
        role = 'high' if i in (0, 14, 28, 42, 55) else ('support' if i in (6, 31) else 'marker')
        sites56.append(mk_site(1000 + i * 100, role, phase=ph, conf=conf, dn=0.05 if not conf else 0.0, reads=reads, bias=0.48, error=0.02))
    frags56 = []
    for start in range(0, n56 - 6, 3):
        calls = [[start + d, z56[start + d], 0.05] for d in (0, 2, 4, 6)]
        frags56.append([0.1, calls])
    c9 = dict(
        chrom='22', gene='G_PROBE', affected=True, sites=sites56, fragments=frags56,
        rounds=[dict(green=True, ratings=[['Unknown', 0]] * n56)],
    )
    probes.append(('max_n56_full_span6_boundaries', c9, {}))

    # Probe 10: High-depth numerical stability (depth=250 reads, prevents log-likelihood underflow!)
    c10 = dict(
        chrom='10', gene='G_PROBE', affected=False,
        sites=[
            mk_site(100, 'high', reads=[[250, 125], [250, 2], [250, 120]], bias=0.50, error=0.01, dn=0.05),
            mk_site(200, 'high', reads=[[250, 3], [250, 122], [250, 2]], bias=0.50, error=0.01, dn=0.05),
            mk_site(300, 'high', reads=[[250, 2], [250, 3], [250, 1]], bias=0.50, error=0.01, dn=0.15),
        ],
        fragments=[[0.0, [[0, 0, 0.02], [1, 1, 0.02], [2, 1, 0.02]]]],
        rounds=[dict(green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0]])],
    )
    probes.append(('high_depth_250_numerical_stability', c10, {}))

    # Probe 11: Exact boundary thresholds on filters (af=0.00999 vs 0.01, AC=4 vs 5, AF=0.02999 vs 0.03, am=0.85 vs 0.8499, Pathogenic 0-star bypass!)
    c11 = dict(
        chrom='11', gene='G_PROBE', affected=False,
        sites=[
            mk_site(100, 'high', af=0.01, ac=1, caf=0.001),       # fails af < 0.01 unless Pathogenic!
            mk_site(200, 'high', af=0.009999, ac=5, caf=0.03),    # fails AC<=4 or AF<0.03!
            mk_site(300, 'high', af=0.009999, ac=4, caf=0.50),    # passes AC<=4!
            mk_site(400, 'high', af=0.009999, ac=50, caf=0.0299), # passes AF<0.03!
            dict(pos=500, af=0.001, AC=1, AF=0.001, phase=None, confirmed='', dn=0.01,
                 reads=[[0, 0], [0, 0], [0, 0]], bias=0.5, error=0.01,
                 csq=[{'gene_id': 'G_PROBE', 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': 0.85}]),
            dict(pos=600, af=0.001, AC=1, AF=0.001, phase=None, confirmed='', dn=0.01,
                 reads=[[0, 0], [0, 0], [0, 0]], bias=0.5, error=0.01,
                 csq=[{'gene_id': 'G_PROBE', 'biotype': 'protein_coding', 'consequence': 'missense_variant', 'am_pathogenicity': 0.8499}]),
        ],
        fragments=[],
        rounds=[
            # t=0: site 0 gets Pathogenic 0-star (bypasses af=0.01, gets bit 2 from high, NOT bit 4!), site 1 stays excluded
            dict(green=True, ratings=[['Pathogenic', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            # t=1: site 1 gets Likely Pathogenic 1-star (bypasses AC/AF, gets bits 2|4!)
            dict(green=True, ratings=[['Pathogenic', 0], ['Likely Pathogenic', 1], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
        ],
    )
    probes.append(('filter_boundary_thresholds_and_0star_bypass', c11, {}))

    return probes
