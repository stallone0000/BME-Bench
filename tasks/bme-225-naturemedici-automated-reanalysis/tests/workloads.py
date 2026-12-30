"""Deterministic independent hidden test workloads covering all regimes of CONTRACT.md."""
from __future__ import annotations
import random
from ref_math import RACK_PERMS, brute_force_estimate, ref_partners, ref_marks, ref_releases, evaluate_focus_dispatch_values


def _mk_site(
    pos: int,
    gene: str = 'G1',
    af: float | None = 0.001,
    ac: int = 1,
    caf: float = 0.002,
    phase=None,
    confirmed: str = '',
    dn: float = 0.01,
    reads=None,
    bias: float = 0.45,
    error: float = 0.01,
    csq=None,
    rack=None,
) -> dict:
    st = dict(
        pos=pos,
        af=af,
        AC=ac,
        AF=caf,
        phase=phase,
        confirmed=confirmed,
        dn=dn,
        reads=reads if reads is not None else [[0, 0], [0, 0], [0, 0]],
        bias=bias,
        error=error,
        csq=csq if csq is not None else [dict(gene_id=gene, biotype='protein_coding', consequence='frameshift', am_pathogenicity=0.90)],
    )
    if rack is not None:
        st['rack'] = rack
    return st


# =====================================================================
# Family 2: Adversarial Evidence Updates (18 cases, 1-5 rounds)
# =====================================================================
def build_evidence_update_cases() -> list[tuple[str, dict]]:
    cases = []

    # 1. Approval gap does NOT erase history or re-emit on reinstatement
    sites = [_mk_site(100 + i * 50, 'GA') for i in range(3)]
    cases.append(('ev_approval_gap_no_reemit', dict(
        chrom='1', gene='GA', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], [], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=False, ratings=[['Pathogenic', 3], ['Pathogenic', 2], ['Unknown', 0]]),  # non-qualifying!
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),   # same as t=0 -> NO emit
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0]]),   # 2 > 1 -> EMIT!
        ],
    )))

    # 2. Benign 0-star does NOT exclude, Benign 1-star DOES exclude; Likely benign 1-star excludes
    sites = [
        _mk_site(100, 'GB', csq=[dict(gene_id='GB', biotype='protein_coding', consequence='stop_gained')]),
        _mk_site(200, 'GB', csq=[dict(gene_id='GB', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.85)]),
        _mk_site(300, 'GB', csq=[dict(gene_id='GB', biotype='protein_coding', consequence='splice_donor')]),
    ]
    cases.append(('ev_benign_star_thresholds', dict(
        chrom='2', gene='GB', affected=True, sites=sites, fragments=[], molecules=[], orders=[[], [], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Benign', 0], ['Likely benign', 0], ['Benign', 1]]),
            dict(slots=1, green=True, ratings=[['Benign', 1], ['Unknown', 0], ['Likely benign', 1]]),
            dict(slots=1, green=True, ratings=[['Benign', 0], ['Unknown', 0], ['Benign', 0]]),
            dict(slots=1, green=True, ratings=[['Likely pathogenic', 0], ['Unknown', 0], ['Unknown', 0]]),
        ],
    )))

    # 3. Pathogenic 0-star bypasses AF>=0.01 and AC>4&AF>=0.03 filters WITHOUT setting bit 4
    sites = [
        _mk_site(100, 'GC', af=0.05, ac=10, caf=0.08, csq=[dict(gene_id='GC', biotype='protein_coding', consequence='frameshift')]),
        _mk_site(200, 'GC', af=0.01, ac=4, caf=0.03, csq=[dict(gene_id='GC', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.90)]),
        _mk_site(300, 'GC', af=None, ac=5, caf=0.0299, csq=[dict(gene_id='GC', biotype='snRNA', consequence='splice_acceptor')]),
        _mk_site(400, 'GC', af=0.0099, ac=5, caf=0.03, csq=[dict(gene_id='GC', biotype='lncRNA', mane_id='NM_001234.1', consequence='stop_gained')]),
    ]
    cases.append(('ev_freq_and_transcript_boundaries', dict(
        chrom='3', gene='GC', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Pathogenic', 0], ['Likely pathogenic', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 0], ['Unknown', 0], ['Pathogenic', 0]]),
            dict(slots=1, green=True, ratings=[['Likely pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
        ],
    )))

    # 4. Pair requires BOTH masks > 0 AND at least one bit 2 or 4: (bit1, bit1) does NOT qualify!
    sites = [
        _mk_site(100, 'GD', csq=[dict(gene_id='GD', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.85)]),
        _mk_site(200, 'GD', csq=[dict(gene_id='GD', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.99)]),
        _mk_site(300, 'GD', csq=[dict(gene_id='GD', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.8499)]),
    ]
    cases.append(('ev_bit1_only_nonqualifying', dict(
        chrom='4', gene='GD', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1]]),
        ],
    )))

    # 5. Text-only change (Pathogenic -> Likely pathogenic same stars), star drop & regain, bit drop & regain
    sites = [
        _mk_site(100, 'GE', csq=[dict(gene_id='GE', biotype='protein_coding', consequence='missense_variant&splice_donor', am_pathogenicity=0.90)]),
        _mk_site(200, 'GE', csq=[dict(gene_id='GE', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.88)]),
    ]
    cases.append(('ev_text_change_and_star_history', dict(
        chrom='5', gene='GE', affected=True, sites=sites, fragments=[], molecules=[], orders=[[], [], [], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Likely pathogenic', 2], ['Unknown', 0]]),  # text only -> NO emit
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0]]),         # star drop -> NO emit
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 1]]),      # right gains bit 4 -> EMIT
            dict(slots=1, green=True, ratings=[['Pathogenic', 3], ['Pathogenic', 2]]),      # simultaneous gains -> ONE emit
        ],
    )))

    # 6. Non-qualifying snapshot with high stars does NOT pollute per-pair history
    sites = [
        _mk_site(100, 'GF', csq=[dict(gene_id='GF', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.9)]),
        _mk_site(200, 'GF', csq=[dict(gene_id='GF', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.9)]),
        _mk_site(300, 'GF', csq=[dict(gene_id='GF', biotype='protein_coding', consequence='frameshift')]),
    ]
    cases.append(('ev_nonqualifying_does_not_pollute_history', dict(
        chrom='6', gene='GF', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], [], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Pathogenic', 3], ['Benign', 1], ['Unknown', 0]]),   # (0,1) excluded; (0,2) qualifies with 0=3*!
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),  # (0,1) first qualifies with 0=1*!
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0]]),  # (0,1) emits (2>1); (0,2) does NOT emit (2<=3)!
            dict(slots=1, green=True, ratings=[['Pathogenic', 3], ['Unknown', 0], ['Unknown', 0]]),  # (0,1) emits (3>2); (0,2) does NOT emit (3<=3)!
        ],
    )))

    # 7. Partner exclusions use direct fields ONLY, NOT phase-propagated confirmations!
    sites = [
        _mk_site(100, 'GG', confirmed='M', phase=[1, 0]),
        _mk_site(200, 'GG', confirmed='', phase=[1, 0]),   # (0,1) excluded by same phase side
        _mk_site(300, 'GG', confirmed='', phase=[1, 1]),   # implied F! paired with 4 (confirmed F) MUST still be in partners!
        _mk_site(400, 'GG', confirmed='M', phase=None),    # (0,3) excluded by both confirmed M; (1,3) ALLOWED even though 1 is implied M!
        _mk_site(500, 'GG', confirmed='F', phase=None),    # (2,4) ALLOWED even though 2 is implied F!
    ]
    cases.append(('ev_direct_partner_exclusions_no_propagation', dict(
        chrom='7', gene='GG', affected=False, sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=2, green=True, ratings=[['Unknown', 0]] * 5)],
    )))

    # 8. Empty events routine case & empty events focus case
    sites = [_mk_site(100 + i * 50, 'GH', af=0.05, ac=10, caf=0.05) for i in range(4)]
    cases.append(('ev_empty_routine', dict(
        chrom='8', gene='GH', affected=False, sites=sites, fragments=[], molecules=[], orders=[[]],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0]] * 4),
            dict(slots=1, green=False, ratings=[['Pathogenic', 2]] * 4),
        ],
    )))
    cases.append(('ev_empty_focus', dict(
        chrom='9', gene='GH', affected=True, focus=[0, 2, 3], sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=1, green=False, flip=0.05, ratings=[['Pathogenic', 2]] * 4)],
    )))

    # 9. Wrong gene_id and wrong biotype without NM mane_id excluded; multi-transcript OR works
    sites = [
        _mk_site(100, 'GI', csq=[
            dict(gene_id='OTHER', biotype='protein_coding', consequence='frameshift', am_pathogenicity=0.99),
            dict(gene_id='GI', biotype='pseudogene', consequence='stop_gained', am_pathogenicity=0.99),
        ]),
        _mk_site(200, 'GI', csq=[
            dict(gene_id='GI', biotype='lncRNA', mane_id='ENST0001', consequence='frameshift'),
            dict(gene_id='GI', biotype='lncRNA', mane_id='NM_000123.4', consequence='missense_variant', am_pathogenicity=0.86),
        ]),
        _mk_site(300, 'GI', csq=[
            dict(gene_id='GI', biotype='snRNA', consequence='intron_variant&splice_acceptor&non_coding'),
            dict(gene_id='GI', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.85),
        ]),
    ]
    cases.append(('ev_transcript_multi_or_and_filtering', dict(
        chrom='10', gene='GI', affected=False, sites=sites, fragments=[], molecules=[], orders=[[]],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
        ],
    )))

    # 10. Star strength is ZERO without bit 4 (e.g. Unknown with 3 stars -> star strength 0)
    sites = [_mk_site(100 + i * 100, 'GJ') for i in range(2)]
    cases.append(('ev_stars_without_bit4_ignored', dict(
        chrom='11', gene='GJ', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], [], []],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 3], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Unknown', 3], ['Unknown', 2]]),       # no new bit or bit4 star -> NO emit
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0]]),    # gains bit 4 and star 1 -> EMIT
            dict(slots=1, green=True, ratings=[['Unknown', 3], ['Unknown', 0]]),       # drops bit 4 -> NO emit
        ],
    )))

    # 11-18. 8 randomized 5-round adversarial evidence cases with AC/AF tuples, loss/reinstatement, stars 0-3
    rng = random.Random(10101)
    for k in range(8):
        n = rng.randint(4, 9)
        gene = f'GR{k}'
        st_list = []
        for i in range(n):
            ac_v = [rng.randint(0, 8)] if rng.random() < 0.4 else rng.randint(0, 8)
            af_v = [round(rng.uniform(0.0, 0.05), 4)] if rng.random() < 0.4 else round(rng.uniform(0.0, 0.05), 4)
            pop_af = None if rng.random() < 0.2 else round(rng.uniform(0.0, 0.02), 4)
            csqs = []
            for _ in range(rng.randint(1, 3)):
                csqs.append(dict(
                    gene_id=gene if rng.random() < 0.8 else 'WRONG',
                    biotype=rng.choice(['protein_coding', 'snRNA', 'lncRNA']),
                    mane_id='NM_123' if rng.random() < 0.3 else '',
                    consequence='&'.join(rng.sample(['missense_variant', 'frameshift', 'stop_gained', 'splice_donor', 'splice_acceptor', 'synonymous_variant'], rng.randint(1, 2))),
                    am_pathogenicity=None if rng.random() < 0.2 else round(rng.choice([0.849, 0.85, 0.91, 0.40]), 3),
                ))
            st_list.append(_mk_site(
                100 + i * 75, gene, af=pop_af, ac=ac_v, caf=af_v,
                confirmed=rng.choice(['', '', '', 'M', 'F']),
                csq=csqs,
            ))
        n_r = rng.randint(3, 5)
        rounds = []
        for r in range(n_r):
            ratings = [[rng.choice(['Unknown', 'Benign', 'Likely benign', 'Pathogenic', 'Likely pathogenic']),
                        rng.randint(0, 3)] for _ in range(n)]
            rounds.append(dict(slots=rng.randint(0, 2), green=(rng.random() < 0.78), ratings=ratings))
        cases.append((f'ev_rand_{k}', dict(
            chrom=str((k % 22) + 1), gene=gene, affected=bool(k % 2),
            sites=st_list, fragments=[], molecules=[], orders=[[] for _ in range(n_r - 1)], rounds=rounds,
        )))

    return cases


# =====================================================================
# Family 3: Exact Small-Block Posterior Audit (24 cases, <= 6 unconfirmed)
# Verified to 1e-5 against independent brute_force_estimate!
# =====================================================================
def _sample_small_exact_case(
    rng: random.Random,
    name: str,
    n_sites: int,
    n_unconf: int,
    has_rack: bool,
    has_focus: bool,
    zero_depth_all: bool = False,
    high_depth: bool = False,
    deterministic_obs: bool = False,
    reset_mode: str = 'mixed',
    mol_samples: tuple[str, ...] = ('P', 'M', 'F', 'S'),
    force_phase_conf_prop: bool = False,
    affected: bool | None = None,
) -> tuple[str, dict]:
    sm = rng.randint(0, 1)
    sf = rng.randint(0, 1)
    aff = rng.choice([True, False]) if affected is None else affected
    z = [rng.randint(0, 1) for _ in range(n_sites)]
    dn_list = [0.0 if (not force_phase_conf_prop and rng.random() < 0.2) else round(rng.uniform(0.03, 0.20), 4) for _ in range(n_sites)]
    d = [1 if rng.random() < dn_list[i] else 0 for i in range(n_sites)]

    unconf_set = set(rng.sample(range(n_sites), min(n_sites, n_unconf)))
    if force_phase_conf_prop and n_sites >= 4:
        unconf_set.discard(0)
        unconf_set.add(2)
        if len(unconf_set) > 6:
            unconf_set = set(sorted(unconf_set)[:6])
    confirmed = []
    for i in range(n_sites):
        if i not in unconf_set:
            d[i] = 0
            confirmed.append('M' if z[i] == 0 else 'F')
        else:
            confirmed.append('')

    phase = [None] * n_sites
    iv_used = [0] * n_sites
    if force_phase_conf_prop and n_sites >= 4:
        # Site 0 confirmed, site 2 unconfirmed (with dn > 0!) on opposite side of phase set 1!
        orient = rng.randint(0, 1)
        phase[0] = [1, z[0] ^ orient]
        phase[2] = [1, z[2] ^ orient]
        dn_list[2] = 0.18
        for idx in range(0, 3):
            iv_used[idx] += 1
    elif n_sites >= 3 and rng.random() < 0.75:
        s0 = rng.randint(0, n_sites - 2)
        e0 = min(n_sites - 1, s0 + rng.randint(1, min(6, n_sites - 1 - s0)))
        members = sorted(set([s0, e0] + [i for i in range(s0 + 1, e0) if rng.random() < 0.5]))
        orient = rng.randint(0, 1)
        for m in members:
            phase[m] = [1, z[m] ^ orient]
        for idx in range(s0, e0 + 1):
            iv_used[idx] += 1

    sites = []
    prev_a = rng.randint(0, 5)
    for i in range(n_sites):
        bias = round(rng.uniform(0.28, 0.62), 4)
        err = round(rng.uniform(0.005, 0.06), 4)
        cM = 1 if (z[i] == 0 and d[i] == 0) else 0
        cF = 1 if (z[i] == 1 and d[i] == 0) else 0
        cS = 1 if ((z[i] == 0 and d[i] == 0 and sm == 1) or (z[i] == 1 and d[i] == 0 and sf == 1)) else 0
        carr = (cM, cF, cS)
        reads = []
        for c in carr:
            if zero_depth_all:
                depth = 0
            elif high_depth:
                depth = rng.choice([200, 238, 250])
            else:
                depth = 0 if rng.random() < 0.35 else rng.randint(1, 18)
            r = bias if c else err
            k = sum(1 for _ in range(depth) if rng.random() < r)
            reads.append([depth, k])
        rack = None
        if has_rack:
            if reset_mode == 'zero':
                reset = 0.0
            elif reset_mode == 'one':
                reset = 1.0
            else:
                reset = round(rng.uniform(0.05, 0.45), 4)
            a = rng.randint(0, 5) if i == 0 else (prev_a if rng.random() < (1.0 - reset) else rng.randint(0, 5))
            prev_a = a
            qc = [round(rng.uniform(0.4, 2.0), 4) for _ in range(6)]
            qc[a] = round(qc[a] * rng.uniform(1.1, 3.0), 4)
            channels = []
            for m in range(3):
                if zero_depth_all or (i == n_sites // 2 and reset_mode == 'zero'):
                    depth = 0  # tests rack state propagating across zero-depth gap!
                elif high_depth:
                    depth = rng.choice([180, 250])
                else:
                    depth = 0 if rng.random() < 0.25 else rng.randint(2, 20)
                c = carr[RACK_PERMS[a][m]]
                r = bias if c else err
                k = sum(1 for _ in range(depth) if rng.random() < r)
                channels.append([depth, k])
            rack = [reset, qc, channels]
        sites.append(_mk_site(100 + i * 80, name, phase=phase[i], confirmed=confirmed[i], dn=dn_list[i],
                              reads=reads, bias=bias, error=err, rack=rack))

    fragments = []
    if n_sites >= 2 and not zero_depth_all:
        for _ in range(rng.randint(1, 2)):
            s0 = rng.randint(0, n_sites - 2)
            e0 = min(n_sites - 1, s0 + rng.randint(1, min(6, n_sites - 1 - s0)))
            if max(iv_used[s0:e0 + 1]) >= 5:
                continue
            idxs = sorted(set([s0, e0] + [i for i in range(s0 + 1, e0) if rng.random() < 0.5]))
            junk = 0.0 if deterministic_obs else round(rng.uniform(0.0, 0.25), 4)
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for idx in idxs:
                fl = 0.0 if deterministic_obs else round(rng.uniform(0.01, 0.18), 4)
                bit = rng.randint(0, 1) if is_junk else (((1 - z[idx]) if tmpl == 0 else z[idx]) ^ (1 if rng.random() < fl else 0))
                calls.append([idx, bit, fl])
            fragments.append([junk, calls])
            for idx in range(s0, e0 + 1):
                iv_used[idx] += 1

    molecules = []
    if n_sites >= 2 and mol_samples:
        for samp in mol_samples:
            s0 = rng.randint(0, n_sites - 2)
            e0 = rng.randint(s0 + 1, n_sites - 1)
            if max(iv_used[s0:e0 + 1]) >= 6:
                continue
            idxs = sorted(set([s0, e0] + [i for i in range(s0 + 1, e0) if rng.random() < 0.6]))
            junk = 0.0 if deterministic_obs else round(rng.uniform(0.0, 0.25), 4)
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for c_i, idx in enumerate(idxs):
                sw = 0.0 if (c_i == 0 or deterministic_obs) else round(rng.uniform(0.02, 0.28), 4)
                if c_i > 0 and (not is_junk) and rng.random() < sw:
                    tmpl ^= 1
                fl = 0.0 if deterministic_obs else round(rng.uniform(0.01, 0.18), 4)
                if is_junk:
                    bit = rng.randint(0, 1)
                else:
                    zi, di = z[idx], d[idx]
                    if samp == 'P':
                        alt = (1 - zi) if tmpl == 0 else zi
                    elif samp == 'M':
                        alt = (1 if (zi == 0 and di == 0) else 0) if tmpl == 0 else 0
                    elif samp == 'F':
                        alt = (1 if (zi == 1 and di == 0) else 0) if tmpl == 0 else 0
                    else:
                        alt = (1 if (zi == 0 and di == 0 and sm == 1) else 0) if tmpl == 0 else (1 if (zi == 1 and di == 0 and sf == 1) else 0)
                    bit = alt ^ (1 if rng.random() < fl else 0)
                calls.append([idx, bit, fl, sw])
            molecules.append([samp, junk, calls])
            for idx in range(s0, e0 + 1):
                iv_used[idx] += 1

    rnd = dict(slots=1, green=True, ratings=[['Pathogenic', 1] if i < 4 else ['Unknown', 0] for i in range(n_sites)])
    case = dict(chrom='1', gene=name, affected=aff, sites=sites, fragments=fragments, molecules=molecules, orders=[], rounds=[rnd])
    if has_focus:
        K = min(n_sites, rng.randint(2, min(6, n_sites)))
        case['focus'] = sorted(rng.sample(range(n_sites), K))
        rnd['flip'] = 0.05
    return name, case


def build_exact_posterior_audit_cases() -> list[tuple[str, dict]]:
    rng = random.Random(202603)
    specs = [
        dict(name='ex_zero_depth_prior_and_phase', n_sites=5, n_unconf=5, has_rack=False, has_focus=True, zero_depth_all=True, mol_samples=(), affected=False),
        dict(name='ex_zero_depth_with_rack_and_mols', n_sites=6, n_unconf=6, has_rack=True, has_focus=True, zero_depth_all=True, reset_mode='zero', mol_samples=('P', 'M', 'S'), affected=True),
        dict(name='ex_phase_conf_propagation_keeps_dn', n_sites=6, n_unconf=4, has_rack=False, has_focus=True, mol_samples=('M', 'F', 'S'), force_phase_conf_prop=True, affected=True),
        dict(name='ex_deterministic_error_free_all', n_sites=6, n_unconf=6, has_rack=False, has_focus=True, deterministic_obs=True, mol_samples=('P', 'M', 'F', 'S'), affected=False),
        dict(name='ex_rack_reset_zero_constant_perm', n_sites=8, n_unconf=6, has_rack=True, has_focus=True, reset_mode='zero', mol_samples=('P', 'S'), affected=True),
        dict(name='ex_rack_reset_one_indep_perm', n_sites=6, n_unconf=6, has_rack=True, has_focus=True, reset_mode='one', mol_samples=('M', 'F'), affected=False),
        dict(name='ex_rack_high_depth_250_stability', n_sites=6, n_unconf=5, has_rack=True, has_focus=True, high_depth=True, mol_samples=('P', 'M'), affected=True),
        dict(name='ex_high_depth_250_no_rack', n_sites=7, n_unconf=5, has_rack=False, has_focus=False, high_depth=True, mol_samples=('F', 'S'), affected=False),
        dict(name='ex_mol_M_only_switch', n_sites=6, n_unconf=6, has_rack=False, has_focus=True, mol_samples=('M', 'M'), affected=False),
        dict(name='ex_mol_F_only_switch', n_sites=6, n_unconf=6, has_rack=False, has_focus=True, mol_samples=('F', 'F'), affected=True),
        dict(name='ex_mol_S_only_affected_true', n_sites=6, n_unconf=6, has_rack=False, has_focus=True, mol_samples=('S', 'S'), affected=True),
        dict(name='ex_mol_S_only_affected_false', n_sites=6, n_unconf=6, has_rack=False, has_focus=True, mol_samples=('S', 'S'), affected=False),
        dict(name='ex_12sites_6unconf_long_mols_rack', n_sites=12, n_unconf=6, has_rack=True, has_focus=True, mol_samples=('P', 'M', 'F', 'S'), affected=True),
        dict(name='ex_14sites_6unconf_long_mols_rack', n_sites=14, n_unconf=6, has_rack=True, has_focus=True, mol_samples=('P', 'M', 'F', 'S'), affected=False),
        dict(name='ex_minimal_2sites_focus', n_sites=2, n_unconf=2, has_rack=True, has_focus=True, mol_samples=('P', 'S'), affected=True),
        dict(name='ex_minimal_2sites_routine', n_sites=2, n_unconf=2, has_rack=False, has_focus=False, mol_samples=('M',), affected=False),
    ]
    out = [_sample_small_exact_case(rng, **sp) for sp in specs]
    # Add 8 more randomized combined exact audit cases (including empty-events focus case)
    for k in range(8):
        name, c = _sample_small_exact_case(
            rng, f'ex_combined_{k}',
            n_sites=rng.randint(4, 11),
            n_unconf=rng.randint(3, 6),
            has_rack=(k % 3 != 0),
            has_focus=(k % 2 == 0),
            mol_samples=('P', 'M', 'F', 'S')[:rng.randint(2, 4)],
        )
        if k == 7:
            c['rounds'][0]['green'] = False  # empty events with focus=True!
            c['focus'] = [0, 1, 2]
            c['rounds'][0]['flip'] = 0.05
        out.append((name, c))
    return out


# =====================================================================
# Family 4: Routine Dispatch Policy (14 cases)
# =====================================================================
def build_dispatch_routine_cases() -> list[tuple[str, dict]]:
    cases = []

    # 1. Classic 2-slot max-weight matching trap where greedy 1-by-1 FAILS!
    # Sites 0,1,2,3: edges (1,2) has highest priority (bit 4 on both -> 1+b=3),
    # while (0,1) and (2,3) each have 1+b=2, so (0,1)+(2,3) beats (1,2) alone!
    sites = [
        _mk_site(100, 'DR1', reads=[[0, 0], [0, 0], [0, 0]]),
        _mk_site(200, 'DR1', reads=[[0, 0], [0, 0], [0, 0]]),
        _mk_site(300, 'DR1', reads=[[0, 0], [0, 0], [0, 0]]),
        _mk_site(400, 'DR1', reads=[[0, 0], [0, 0], [0, 0]]),
    ]
    # Make (0,2), (0,3), (1,3) excluded by same phase side? No: use confirmed!
    # Actually: site 0 confirmed M, site 3 confirmed F; site 1 & 2 unconfirmed.
    # Make (0,1) & (2,3) have high priority via ticket age (emitted at t=0, t=2), while (1,2) emitted at t=2 with bit4 on both!
    sites[0]['confirmed'] = 'M'
    sites[3]['confirmed'] = 'M'  # excludes (0,3)
    sites[1]['phase'] = [1, 0]
    sites[3]['phase'] = [1, 0]   # excludes (1,3)? Wait: 0=M, 3=M -> (0,3) excluded. Make (0,2) excluded by phase [2,0]!
    sites[0]['phase'] = [2, 0]
    sites[2]['phase'] = [2, 0]   # excludes (0,2)!
    # Remaining pairs: (0,1), (1,2), (2,3)!
    # Give (1,2) bit 4 on both (1+b=3, age=1 -> 3x), while (0,1) and (2,3) have age=2, 1+b=2 -> 4x each -> sum 8x vs 3x!
    # Wait: even better, make (1,2) strictly highest SINGLE edge (e.g. age=3, b=2 -> 3*3=9),
    # and (0,1), (2,3) each age=3, b=1 -> 3*2=6 each -> sum 12 > 9!
    sites_m = [
        _mk_site(100, 'DR1', confirmed='M', phase=[2, 0]),
        _mk_site(200, 'DR1', phase=[1, 0]),
        _mk_site(300, 'DR1', phase=[2, 0]),
        _mk_site(400, 'DR1', confirmed='M', phase=[1, 0]),
    ]
    cases.append(('dr_greedy_matching_trap', dict(
        chrom='1', gene='DR1', affected=False, sites=sites_m, fragments=[], molecules=[], orders=[[], []],
        rounds=[
            dict(slots=0, green=True, ratings=[['Unknown', 0], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
            dict(slots=0, green=True, ratings=[['Unknown', 0], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
            dict(slots=2, green=True, ratings=[['Unknown', 0], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
        ],
    )))

    # 2. Exact lexicographic tie-breaking with identical sites and 2 slots
    sites = [_mk_site(100 + i * 50, 'DR2') for i in range(5)]
    cases.append(('dr_lex_tiebreak_2slots', dict(
        chrom='2', gene='DR2', affected=False, sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=2, green=True, ratings=[['Pathogenic', 1]] * 5)],
    )))

    # 3. Ticket expiry boundary: latest event at t-2 (eligible) vs t-3 (expired!)
    sites = [_mk_site(100 + i * 50, 'DR3') for i in range(4)]
    cases.append(('dr_ticket_expiry_t2_vs_t3', dict(
        chrom='3', gene='DR3', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], [], []],
        rounds=[
            dict(slots=0, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),   # (0,1) t=0 -> expired at t=3!
            dict(slots=0, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),# (0,2),(1,2) t=1 -> eligible at t=3 (t-2)!
            dict(slots=0, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
            dict(slots=2, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
        ],
    )))

    # 4. Consecutive group gap <= 2 preserves f=0 vs gap == 3 resets f=3!
    sites = [_mk_site(100 + i * 50, 'DR4') for i in range(4)]
    cases.append(('dr_ticket_group_gap_2_vs_3', dict(
        chrom='4', gene='DR4', affected=False, sites=sites, fragments=[], molecules=[], orders=[[], [], [], []],
        rounds=[
            dict(slots=0, green=True, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1]]),  # all emit at t=0
            dict(slots=0, green=False, ratings=[['Pathogenic', 1]] * 4),  # approval gap counts toward time!
            dict(slots=0, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1]]),   # (0,1),(0,2),(0,3) emit at t=2 (gap=2 -> f=0!)
            dict(slots=0, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 1], ['Pathogenic', 2], ['Pathogenic', 1]]),   # (2,3) emits at t=3 (gap=3 -> f=3!), (0,2) emits at t=3 (f=0!)
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 1], ['Pathogenic', 2], ['Pathogenic', 1]]),
        ],
    )))

    # 5. Prior consumed sites block reuse even after new release event
    sites = [_mk_site(100 + i * 50, 'DR5') for i in range(5)]
    cases.append(('dr_prior_consumed_blocks_reuse', dict(
        chrom='5', gene='DR5', affected=True, sites=sites, fragments=[], molecules=[], orders=[[[0, 1]], [[2, 3]]],
        rounds=[
            dict(slots=1, green=True, ratings=[['Pathogenic', 1]] * 5),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2]] * 5),
            dict(slots=2, green=True, ratings=[['Pathogenic', 3]] * 5),  # only site 4 free -> no pair free -> []!
        ],
    )))

    # 6. Unapproved wave returns [] even with slots=2 and open tickets
    sites = [_mk_site(100 + i * 50, 'DR6') for i in range(3)]
    cases.append(('dr_unapproved_returns_empty', dict(
        chrom='6', gene='DR6', affected=False, sites=sites, fragments=[], molecules=[], orders=[[]],
        rounds=[
            dict(slots=0, green=True, ratings=[['Pathogenic', 1]] * 3),
            dict(slots=2, green=False, ratings=[['Pathogenic', 2]] * 3),
        ],
    )))

    # 7. Slots == 0 returns []
    cases.append(('dr_zero_slots_returns_empty', dict(
        chrom='7', gene='DR7', affected=False, sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=0, green=True, ratings=[['Pathogenic', 1]] * 3)],
    )))

    # 8-14. 7 randomized routine dispatch cases with 4-8 sites, reads, phase, 0-2 slots, prior orders, 1-5 rounds
    rng = random.Random(30303)
    for k in range(7):
        n = rng.randint(4, 8)
        st_list = []
        for i in range(n):
            reads = [[rng.randint(0, 10), 0] for _ in range(3)]
            for m in range(3):
                if reads[m][0] > 0:
                    reads[m][1] = rng.randint(0, reads[m][0])
            st_list.append(_mk_site(100 + i * 60, f'DRR{k}', reads=reads, dn=round(rng.uniform(0.0, 0.15), 3)))
        n_r = rng.randint(2, 5)
        rounds = []
        for r in range(n_r):
            ratings = [[rng.choice(['Unknown', 'Pathogenic', 'Benign']), rng.randint(0, 3)] for _ in range(n)]
            rounds.append(dict(slots=rng.randint(0, 2), green=(r == 0 or rng.random() < 0.8), ratings=ratings))
        # Valid non-overlapping prior orders
        used = set()
        orders = []
        for r in range(n_r - 1):
            if rng.random() < 0.4 and n - len(used) >= 2:
                free = [i for i in range(n) if i not in used]
                a, b = sorted(rng.sample(free, 2))
                used.update([a, b])
                orders.append([[a, b]])
            else:
                orders.append([])
        cases.append((f'dr_rand_{k}', dict(
            chrom=str(k + 8), gene=f'DRR{k}', affected=bool(k % 2),
            sites=st_list, fragments=[], molecules=[], orders=orders, rounds=rounds,
        )))
    return cases


# =====================================================================
# Family 5: Focus 3-Stage Contingent Assay Planning (14 cases)
# =====================================================================
def build_dispatch_focus_cases() -> list[tuple[str, dict]]:
    cases = []

    # Deterministically reconstruct our verified 3-stage trap cases (myopic1, stage2, consumed-in-charge)!
    rng = random.Random(77777)
    target_trials = {
        9: 'df_trap_myopic_1',
        30: 'df_trap_myopic_2',
        40: 'df_trap_myopic_3',
        145: 'df_trap_stage2_1',
        149: 'df_trap_stage2_2',
        24: 'df_trap_consumed_charge_1',
        58: 'df_trap_consumed_charge_2',
    }
    max_trial = max(target_trials)
    for trial in range(max_trial + 1):
        K = 6
        sites = []
        for i in range(K):
            reads = [[rng.randint(0, 4), 0], [rng.randint(0, 4), 0], [rng.randint(0, 3), 0]]
            for m in range(3):
                if reads[m][0] > 0:
                    reads[m][1] = rng.randint(0, reads[m][0])
            sites.append(_mk_site(100 + i * 100, 'GT', dn=0.02, reads=reads, bias=0.45, error=0.02))
        mols = []
        for _ in range(rng.randint(1, 3)):
            idxs = sorted(rng.sample(range(K), rng.randint(2, 4)))
            calls = [[idx, rng.randint(0, 1), round(rng.uniform(0.02, 0.15), 3),
                      0.0 if ci == 0 else round(rng.uniform(0.02, 0.18), 3)] for ci, idx in enumerate(idxs)]
            mols.append(['P', round(rng.uniform(0.0, 0.1), 3), calls])
        n_rounds = rng.randint(1, 3)
        rounds = []
        for r in range(n_rounds):
            ratings = []
            for i in range(K):
                if r == 0:
                    ratings.append(rng.choice([['Unknown', 0], ['Pathogenic', 1], ['Benign', 1]]))
                else:
                    prev = rounds[r - 1]['ratings'][i]
                    ratings.append(rng.choice([prev, ['Pathogenic', min(3, prev[1] + 1)], ['Unknown', 0]]))
            rounds.append(dict(slots=1, green=True, flip=round(rng.uniform(0.01, 0.15), 3), ratings=ratings))
        orders = []
        if n_rounds >= 2 and rng.random() < 0.5:
            p_prev = sorted(rng.sample(range(K), 2))
            orders.append([p_prev])
            for _ in range(n_rounds - 2):
                orders.append([])
        else:
            orders = [[] for _ in range(n_rounds - 1)]
        aff = rng.choice([True, False])
        if trial in target_trials:
            cases.append((target_trials[trial], dict(
                chrom='1', gene='GT', affected=aff, focus=list(range(K)),
                sites=sites, fragments=[], molecules=mols, orders=orders, rounds=rounds,
            )))

    # 8. Zero-probability report branch (flip=0.0 with deterministic opposite-phase pair in focus!)
    sites = [
        _mk_site(100, 'DFZ', phase=[1, 0]),
        _mk_site(200, 'DFZ', phase=[1, 1]),  # always trans -> R=0 has probability 0 when flip=0!
        _mk_site(300, 'DFZ'),
        _mk_site(400, 'DFZ'),
    ]
    cases.append(('df_zero_prob_branch_flip0', dict(
        chrom='2', gene='DFZ', affected=False, focus=[0, 1, 2, 3],
        sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=1, green=True, flip=0.0, ratings=[['Pathogenic', 1]] * 4)],
    )))

    # 9. Exact tie lexicographic selection on symmetric focus block
    sites = [_mk_site(100 + i * 50, 'DFT') for i in range(4)]
    cases.append(('df_exact_tie_lex', dict(
        chrom='3', gene='DFT', affected=False, focus=[0, 1, 2, 3],
        sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=1, green=True, flip=0.05, ratings=[['Pathogenic', 1]] * 4)],
    )))

    # 10. Non-focus pairs excluded from E even if they have higher weight!
    sites = [_mk_site(100 + i * 50, 'DFNF') for i in range(5)]
    cases.append(('df_nonfocus_excluded_from_E', dict(
        chrom='4', gene='DFNF', affected=False, focus=[1, 3, 4],
        sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=1, green=True, flip=0.04,
                     ratings=[['Pathogenic', 3], ['Unknown', 0], ['Pathogenic', 3], ['Unknown', 0], ['Unknown', 0]])],
    )))

    # 11. All focus pairs touch consumed sites -> must return [] even though non-focus pairs are free!
    sites = [_mk_site(100 + i * 50, 'DFC') for i in range(5)]
    cases.append(('df_all_focus_consumed_empty', dict(
        chrom='5', gene='DFC', affected=False, focus=[0, 1, 2],
        sites=sites, fragments=[], molecules=[], orders=[[[0, 1]]],
        rounds=[
            dict(slots=1, green=True, flip=0.05, ratings=[['Pathogenic', 1]] * 5),
            dict(slots=1, green=True, flip=0.05, ratings=[['Pathogenic', 2]] * 5),
        ],
    )))

    # 12. Slots == 0 returns []
    cases.append(('df_slots_zero', dict(
        chrom='6', gene='DFC', affected=False, focus=[0, 1, 2],
        sites=sites, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=0, green=True, flip=0.05, ratings=[['Pathogenic', 1]] * 5)],
    )))

    # 13. Unapproved wave returns []
    cases.append(('df_unapproved_empty', dict(
        chrom='7', gene='DFC', affected=False, focus=[0, 1, 2],
        sites=sites, fragments=[], molecules=[], orders=[[]],
        rounds=[
            dict(slots=0, green=True, flip=0.05, ratings=[['Pathogenic', 1]] * 5),
            dict(slots=1, green=False, flip=0.05, ratings=[['Pathogenic', 2]] * 5),
        ],
    )))

    # 14. Final wave (5th wave, t=4) still requires full 3-stage projection!
    sites = [_mk_site(100 + i * 50, 'DFF', reads=[[0, 0], [0, 0], [0, 0]]) for i in range(6)]
    cases.append(('df_final_wave_t4_3stage', dict(
        chrom='8', gene='DFF', affected=True, focus=[0, 1, 2, 3, 4, 5],
        sites=sites, fragments=[],
        molecules=[['P', 0.05, [[0, 1, 0.04, 0.0], [2, 0, 0.04, 0.05], [4, 1, 0.04, 0.05]]]],
        orders=[[], [], [], []],
        rounds=[
            dict(slots=0, green=True, flip=0.05, ratings=[['Unknown', 0]] * 6),
            dict(slots=0, green=True, flip=0.05, ratings=[['Unknown', 0]] * 6),
            dict(slots=0, green=True, flip=0.05, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=0, green=True, flip=0.05, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, flip=0.04, ratings=[['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 1]]),
        ],
    )))

    return cases


# =====================================================================
# Family 6: Large-Block (up to N=56), Max Overlap 6, Depth 250, Boundary Stress (16 cases)
# =====================================================================
def build_large_stress_cases() -> list[tuple[str, dict]]:
    rng = random.Random(50505)
    cases = []

    def gen_large(name: str, n: int, has_rack: bool, has_focus: bool, max_depth: int, extreme_rates: bool, zero_all: bool, n_rounds: int):
        sm, sf = rng.randint(0, 1), rng.randint(0, 1)
        aff = rng.choice([True, False])
        z = [rng.randint(0, 1) for _ in range(n)]
        dn_list = [0.0 if (i % 7 == 0) else (0.2 if (i % 11 == 0) else round(rng.uniform(0.01, 0.15), 4)) for i in range(n)]
        d = [1 if rng.random() < dn_list[i] else 0 for i in range(n)]
        confirmed = ['M' if (z[i] == 0 and d[i] == 0 and rng.random() < 0.08) else
                     ('F' if (z[i] == 1 and d[i] == 0 and rng.random() < 0.08) else '') for i in range(n)]

        iv_used = [0] * n
        phase = [None] * n
        ps_id = 1
        for start in range(0, n - 3, 9):
            e0 = min(n - 1, start + 5)
            members = [start, start + 2, e0]
            if all(iv_used[idx] < 6 for idx in range(start, e0 + 1)):
                orient = rng.randint(0, 1)
                for m in members:
                    phase[m] = [ps_id, z[m] ^ orient]
                for idx in range(start, e0 + 1):
                    iv_used[idx] += 1
                ps_id += 1

        sites = []
        prev_a = rng.randint(0, 5)
        for i in range(n):
            if extreme_rates:
                bias = 0.92 if (i % 2 == 0) else 0.08
                err = 0.0005 if (i % 2 == 0) else 0.001
            else:
                bias = round(rng.uniform(0.30, 0.55), 4)
                err = round(rng.uniform(0.005, 0.04), 4)
            cM = 1 if (z[i] == 0 and d[i] == 0) else 0
            cF = 1 if (z[i] == 1 and d[i] == 0) else 0
            cS = 1 if ((z[i] == 0 and d[i] == 0 and sm == 1) or (z[i] == 1 and d[i] == 0 and sf == 1)) else 0
            carr = (cM, cF, cS)
            reads = []
            for c in carr:
                depth = 0 if zero_all else (max_depth if (i % 5 == 0) else rng.randint(0, min(40, max_depth)))
                r = bias if c else err
                k = sum(1 for _ in range(depth) if rng.random() < r)
                reads.append([depth, k])
            rack = None
            if has_rack:
                reset = round(rng.uniform(0.0, 0.35), 4)
                a = rng.randint(0, 5) if i == 0 else (prev_a if rng.random() < (1.0 - reset) else rng.randint(0, 5))
                prev_a = a
                qc = [round(rng.uniform(0.2, 2.5), 4) for _ in range(6)]
                qc[a] = round(qc[a] * 2.0, 4)
                channels = []
                for m in range(3):
                    depth = 0 if zero_all else (max_depth if (i % 6 == 0) else rng.randint(0, min(30, max_depth)))
                    c = carr[RACK_PERMS[a][m]]
                    r = bias if c else err
                    k = sum(1 for _ in range(depth) if rng.random() < r)
                    channels.append([depth, k])
                rack = [reset, qc, channels]
            sites.append(_mk_site(1000 + i * 250, name, phase=phase[i], confirmed=confirmed[i], dn=dn_list[i],
                                  reads=reads, bias=bias, error=err, rack=rack))

        # Pack up to overlap == 6 with fragments + long spanning P/M/F/S molecules!
        fragments = []
        for s0 in range(0, n - 4, 7):
            e0 = min(n - 1, s0 + 5)
            if max(iv_used[s0:e0 + 1]) >= 6:
                continue
            idxs = [s0, s0 + 2, e0]
            junk = 0.05
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for idx in idxs:
                fl = 0.03
                bit = rng.randint(0, 1) if is_junk else (((1 - z[idx]) if tmpl == 0 else z[idx]) ^ (1 if rng.random() < fl else 0))
                calls.append([idx, bit, fl])
            fragments.append([junk, calls])
            for idx in range(s0, e0 + 1):
                iv_used[idx] += 1

        molecules = []
        # Add 4 spanning molecules across the entire block so overlap hits 6!
        for samp in ('P', 'M', 'F', 'S'):
            if max(iv_used) >= 6:
                break
            idxs = sorted(set([0, n - 1] + rng.sample(range(1, n - 1), min(18, n - 2))))
            junk = 0.08
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for ci, idx in enumerate(idxs):
                sw = 0.0 if ci == 0 else 0.08
                if ci > 0 and (not is_junk) and rng.random() < sw:
                    tmpl ^= 1
                fl = 0.04
                if is_junk:
                    bit = rng.randint(0, 1)
                else:
                    zi, di = z[idx], d[idx]
                    if samp == 'P':
                        alt = (1 - zi) if tmpl == 0 else zi
                    elif samp == 'M':
                        alt = (1 if (zi == 0 and di == 0) else 0) if tmpl == 0 else 0
                    elif samp == 'F':
                        alt = (1 if (zi == 1 and di == 0) else 0) if tmpl == 0 else 0
                    else:
                        alt = (1 if (zi == 0 and di == 0 and sm == 1) else 0) if tmpl == 0 else (1 if (zi == 1 and di == 0 and sf == 1) else 0)
                    bit = alt ^ (1 if rng.random() < fl else 0)
                calls.append([idx, bit, fl, sw])
            molecules.append([samp, junk, calls])
            for idx in range(n):
                iv_used[idx] += 1

        rounds = []
        for r in range(n_rounds):
            ratings = [['Pathogenic', min(3, r + 1)] if (i % 5 == 0) else ['Unknown', 0] for i in range(n)]
            rd = dict(slots=1 if has_focus else 2, green=True, ratings=ratings)
            if has_focus:
                rd['flip'] = 0.05
            rounds.append(rd)

        case = dict(chrom='12', gene=name, affected=aff, sites=sites, fragments=fragments,
                    molecules=molecules, orders=[[] for _ in range(n_rounds - 1)], rounds=rounds)
        if has_focus:
            step = max(1, (n - 1) // 5)
            case['focus'] = sorted(set([min(n - 1, k * step) for k in range(6)]))[:6]
        return name, case

    cases.append(gen_large('ls_max56_overlap6_rack_focus_depth250', 56, True, True, 250, False, False, 3))
    cases.append(gen_large('ls_max56_overlap6_extreme_rates', 56, True, True, 250, True, False, 2))
    cases.append(gen_large('ls_max56_all_zero_depth', 56, True, True, 0, False, True, 2))
    cases.append(gen_large('ls_max56_routine_2slots_5waves', 56, True, False, 238, False, False, 5))
    cases.append(gen_large('ls_max56_no_rack_focus', 56, False, True, 250, False, False, 3))
    for k in range(11):
        cases.append(gen_large(
            f'ls_stress_{k}',
            n=rng.randint(28, 56),
            has_rack=(k % 3 != 0),
            has_focus=(k % 2 == 0),
            max_depth=rng.choice([30, 120, 238, 250]),
            extreme_rates=(k % 4 == 0),
            zero_all=(k == 10),
            n_rounds=rng.randint(1, 5),
        ))
    return cases


# =====================================================================
# Family 7: Four Scored Cohorts A, B, C, D (1,650 families x 4 waves each)
# Calibrated blindly from CONTRACT.md for 15.5%-24% headroom on binding axes!
# =====================================================================
COHORT_CFGS = {
    # Cohort A: Moderate multiplexing + strong long-read P/M/F/S phasing + moderate sparse reads
    'A': dict(
        seed=42000 + ord('A') * 137,
        n_min=11, n_max=15, k_min=6, k_max=6, p_affected=0.22, dn_min=0.02, dn_max=0.08,
        p_conf=0.03, n_phase_sets=4, p_rack=0.95, reset_min=0.03, reset_max=0.10,
        qc_boost_min=1.18, qc_boost_max=1.68, qc_mf_twin=0.58,
        p_zero_read=0.81, p_zero_read_sib=0.64, read_d_min=2, read_d_max=7,
        p_zero_rack=0.13, rack_d_min=6, rack_d_max=12,
        bias_min=0.31, bias_max=0.44, err_min=0.012, err_max=0.041,
        n_frags=6, frag_junk_min=0.02, frag_junk_max=0.08, frag_flip_min=0.01, frag_flip_max=0.04,
        n_mols=6, mol_weights=[0.48, 0.18, 0.18, 0.16], mol_junk_min=0.02, mol_junk_max=0.08,
        mol_sw_min=0.02, mol_sw_max=0.09, mol_flip_min=0.01, mol_flip_max=0.04,
        p_dyn_mol=0.20, p_slot=0.45, assay_flip_min=0.01, assay_flip_max=0.06,
    ),
    # Cohort B: High-noise rack switching + high de novo + high switch/junk long molecules
    'B': dict(
        seed=42000 + ord('B') * 137,
        n_min=14, n_max=20, k_min=6, k_max=6, p_affected=0.33, dn_min=0.04, dn_max=0.15,
        p_conf=0.02, n_phase_sets=5, p_rack=1.00, reset_min=0.06, reset_max=0.17,
        qc_boost_min=1.10, qc_boost_max=1.52, qc_mf_twin=0.68,
        p_zero_read=0.85, p_zero_read_sib=0.66, read_d_min=2, read_d_max=6,
        p_zero_rack=0.17, rack_d_min=4, rack_d_max=10,
        bias_min=0.28, bias_max=0.41, err_min=0.018, err_max=0.052,
        n_frags=7, frag_junk_min=0.03, frag_junk_max=0.11, frag_flip_min=0.01, frag_flip_max=0.05,
        n_mols=7, mol_weights=[0.48, 0.18, 0.18, 0.16], mol_junk_min=0.03, mol_junk_max=0.12,
        mol_sw_min=0.03, mol_sw_max=0.12, mol_flip_min=0.01, mol_flip_max=0.05,
        p_dyn_mol=0.25, p_slot=0.50, assay_flip_min=0.02, assay_flip_max=0.08,
    ),
    # Cohort C: Multi-sample M/F/S molecule + rack HMM coupling regime
    'C': dict(
        seed=42000 + ord('C') * 137,
        n_min=13, n_max=19, k_min=6, k_max=6, p_affected=0.30, dn_min=0.03, dn_max=0.10,
        p_conf=0.03, n_phase_sets=5, p_rack=0.98, reset_min=0.05, reset_max=0.15,
        qc_boost_min=1.12, qc_boost_max=1.60, qc_mf_twin=0.68,
        p_zero_read=0.84, p_zero_read_sib=0.65, read_d_min=2, read_d_max=7,
        p_zero_rack=0.16, rack_d_min=5, rack_d_max=10,
        bias_min=0.30, bias_max=0.43, err_min=0.015, err_max=0.046,
        n_frags=7, frag_junk_min=0.03, frag_junk_max=0.10, frag_flip_min=0.01, frag_flip_max=0.05,
        n_mols=7, mol_weights=[0.48, 0.18, 0.18, 0.16], mol_junk_min=0.03, mol_junk_max=0.10,
        mol_sw_min=0.02, mol_sw_max=0.10, mol_flip_min=0.01, mol_flip_max=0.05,
        p_dyn_mol=0.25, p_slot=0.50, assay_flip_min=0.01, assay_flip_max=0.07,
    ),
    # Cohort D: Heavy dynamic library withdrawal/addition + sibling concordance + multiplexing
    'D': dict(
        seed=42000 + ord('D') * 137,
        n_min=14, n_max=20, k_min=6, k_max=6, p_affected=0.26, dn_min=0.03, dn_max=0.12,
        p_conf=0.03, n_phase_sets=5, p_rack=0.98, reset_min=0.05, reset_max=0.15,
        qc_boost_min=1.13, qc_boost_max=1.60, qc_mf_twin=0.66,
        p_zero_read=0.84, p_zero_read_sib=0.64, read_d_min=2, read_d_max=7,
        p_zero_rack=0.16, rack_d_min=5, rack_d_max=11,
        bias_min=0.30, bias_max=0.43, err_min=0.015, err_max=0.048,
        n_frags=6, frag_junk_min=0.03, frag_junk_max=0.10, frag_flip_min=0.01, frag_flip_max=0.05,
        n_mols=6, mol_weights=[0.46, 0.18, 0.18, 0.18], mol_junk_min=0.03, mol_junk_max=0.11,
        mol_sw_min=0.03, mol_sw_max=0.11, mol_flip_min=0.01, mol_flip_max=0.05,
        p_dyn_mol=0.45, p_slot=0.45, assay_flip_min=0.02, assay_flip_max=0.08,
    ),
}


def generate_cohort_families(cohort_name: str, n_fams: int = 1650) -> list[dict]:
    cfg = COHORT_CFGS[cohort_name]
    rng = random.Random(cfg['seed'])
    out = []
    for fam_id in range(n_fams):
        n = rng.randint(cfg['n_min'], cfg['n_max'])
        sm = rng.randint(0, 1)
        sf = rng.randint(0, 1)
        affected = rng.random() < cfg['p_affected']
        z = [rng.randint(0, 1) for _ in range(n)]
        dn_list = [round(rng.uniform(cfg['dn_min'], cfg['dn_max']), 6) for _ in range(n)]
        d = [1 if rng.random() < dn_list[i] else 0 for i in range(n)]

        confirmed = []
        for i in range(n):
            if d[i] == 0 and rng.random() < cfg['p_conf']:
                confirmed.append('M' if z[i] == 0 else 'F')
            else:
                confirmed.append('')

        K = min(n, rng.randint(cfg['k_min'], cfg['k_max']))
        focus = sorted(rng.sample(range(n), K))
        focus_set = set(focus)

        # Guarantee overlap <= 6 EVEN AFTER up to min(3, K//2) returned linked phase assays!
        max_assays = min(3, K // 2)
        iv_cap = [6] * n
        for idx in range(focus[0], focus[-1] + 1):
            iv_cap[idx] = 6 - max_assays
        iv_used = [0] * n

        phase = [None] * n
        ps_id = 1
        for _ in range(cfg['n_phase_sets']):
            s0 = rng.randint(0, n - 2)
            e0 = min(n - 1, s0 + rng.randint(1, min(6, n - 1 - s0)))
            cands = [i for i in range(s0, e0 + 1) if phase[i] is None]
            if len(cands) < 2:
                continue
            sz = min(len(cands), rng.randint(2, 4))
            members = sorted(rng.sample(cands, sz))
            ms0, me0 = members[0], members[-1]
            if any(iv_used[idx] >= iv_cap[idx] for idx in range(ms0, me0 + 1)):
                continue
            orient = rng.randint(0, 1)
            for m in members:
                phase[m] = [ps_id, z[m] ^ orient]
            for idx in range(ms0, me0 + 1):
                iv_used[idx] += 1
            ps_id += 1

        has_rack = rng.random() < cfg['p_rack']
        gene_name = f'{cohort_name}G{fam_id}'
        base_sites = []
        prev_a = rng.randint(0, 5)
        for i in range(n):
            bias = round(rng.uniform(cfg['bias_min'], cfg['bias_max']), 6)
            err = round(rng.uniform(cfg['err_min'], cfg['err_max']), 6)
            cM = 1 if (z[i] == 0 and d[i] == 0) else 0
            cF = 1 if (z[i] == 1 and d[i] == 0) else 0
            cS = 1 if ((z[i] == 0 and d[i] == 0 and sm == 1) or (z[i] == 1 and d[i] == 0 and sf == 1)) else 0
            carr = (cM, cF, cS)

            reads = []
            for s_m, c in enumerate(carr):
                pzr = cfg['p_zero_read_sib'] if s_m == 2 else cfg['p_zero_read']
                depth = 0 if rng.random() < pzr else rng.randint(cfg['read_d_min'], cfg['read_d_max'])
                r = bias if c else err
                k = sum(1 for _ in range(depth) if rng.random() < r)
                reads.append([depth, k])

            if (i in focus_set and rng.random() < 0.85) or rng.random() < 0.55:
                csq = [dict(gene_id=gene_name, biotype='protein_coding',
                            consequence=rng.choice(['frameshift', 'stop_gained', 'splice_donor', 'missense_variant']),
                            am_pathogenicity=round(rng.uniform(0.86, 0.99), 4) if rng.random() < 0.65 else round(rng.uniform(0.2, 0.8), 4))]
                af = round(rng.uniform(0.0001, 0.005), 6)
                ac = rng.randint(1, 3)
                caf = round(rng.uniform(0.001, 0.01), 6)
            else:
                csq = [dict(gene_id=gene_name, biotype='protein_coding',
                            consequence='missense_variant', am_pathogenicity=round(rng.uniform(0.1, 0.95), 4))]
                af = round(rng.uniform(0.0001, 0.02), 6)
                ac = rng.randint(1, 8)
                caf = round(rng.uniform(0.005, 0.05), 6)

            st = dict(
                pos=1000 + i * 137 + rng.randint(1, 50),
                af=af, AC=ac, AF=caf,
                phase=phase[i],
                confirmed=confirmed[i],
                dn=dn_list[i],
                reads=reads,
                bias=bias,
                error=err,
                csq=csq,
            )
            if has_rack:
                reset = round(rng.uniform(cfg['reset_min'], cfg['reset_max']), 6)
                a = rng.randint(0, 5) if i == 0 else (prev_a if rng.random() < (1.0 - reset) else rng.randint(0, 5))
                prev_a = a
                qc = [round(rng.uniform(0.90, 1.12), 5) for _ in range(6)]
                mf_swap = {0: 2, 2: 0, 1: 3, 3: 1, 4: 5, 5: 4}[a]
                boost = rng.uniform(cfg['qc_boost_min'], cfg['qc_boost_max'])
                qc[a] = round(qc[a] * boost, 5)
                if cfg['qc_mf_twin'] > 0.0:
                    qc[mf_swap] = round(qc[mf_swap] * (1.0 + cfg['qc_mf_twin'] * (boost - 1.0)), 5)
                channels = []
                for m in range(3):
                    depth = 0 if rng.random() < cfg['p_zero_rack'] else rng.randint(cfg['rack_d_min'], cfg['rack_d_max'])
                    c = carr[RACK_PERMS[a][m]]
                    r = bias if c else err
                    k = sum(1 for _ in range(depth) if rng.random() < r)
                    channels.append([depth, k])
                st['rack'] = [reset, qc, channels]
            base_sites.append(st)

        fragments = []
        for _ in range(cfg['n_frags']):
            s0 = rng.randint(0, n - 2)
            e0 = min(n - 1, s0 + rng.randint(1, min(6, n - 1 - s0)))
            if any(iv_used[idx] >= iv_cap[idx] for idx in range(s0, e0 + 1)):
                continue
            idxs = sorted(set([s0, e0] + [i for i in range(s0 + 1, e0) if rng.random() < 0.65]))
            junk = round(rng.uniform(cfg['frag_junk_min'], cfg['frag_junk_max']), 6)
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for idx in idxs:
                fl = round(rng.uniform(cfg['frag_flip_min'], cfg['frag_flip_max']), 6)
                bit = rng.randint(0, 1) if is_junk else (((1 - z[idx]) if tmpl == 0 else z[idx]) ^ (1 if rng.random() < fl else 0))
                calls.append([idx, bit, fl])
            fragments.append([junk, calls])
            for idx in range(s0, e0 + 1):
                iv_used[idx] += 1

        wave_mols_schedule = []
        for _ in range(cfg['n_mols']):
            span = rng.randint(max(2, n // 3), n - 1)
            s0 = rng.randint(0, n - 1 - span)
            e0 = s0 + span
            if any(iv_used[idx] >= iv_cap[idx] for idx in range(s0, e0 + 1)):
                continue
            n_calls = min(e0 - s0 + 1, rng.randint(4, min(12, e0 - s0 + 1)))
            mid = rng.sample(range(s0 + 1, e0), max(0, n_calls - 2)) if e0 > s0 + 1 else []
            idxs = sorted([s0, e0] + mid)
            sample = rng.choices(['P', 'M', 'F', 'S'], weights=cfg['mol_weights'])[0]
            junk = round(rng.uniform(cfg['mol_junk_min'], cfg['mol_junk_max']), 6)
            is_junk = rng.random() < junk
            tmpl = rng.randint(0, 1)
            calls = []
            for c_i, idx in enumerate(idxs):
                sw = 0.0 if c_i == 0 else round(rng.uniform(cfg['mol_sw_min'], cfg['mol_sw_max']), 6)
                if c_i > 0 and (not is_junk) and rng.random() < sw:
                    tmpl ^= 1
                fl = round(rng.uniform(cfg['mol_flip_min'], cfg['mol_flip_max']), 6)
                if is_junk:
                    bit = rng.randint(0, 1)
                else:
                    zi, di = z[idx], d[idx]
                    if sample == 'P':
                        alt = (1 - zi) if tmpl == 0 else zi
                    elif sample == 'M':
                        alt = (1 if (zi == 0 and di == 0) else 0) if tmpl == 0 else 0
                    elif sample == 'F':
                        alt = (1 if (zi == 1 and di == 0) else 0) if tmpl == 0 else 0
                    else:
                        alt = (1 if (zi == 0 and di == 0 and sm == 1) else 0) if tmpl == 0 else (1 if (zi == 1 and di == 0 and sf == 1) else 0)
                    bit = alt ^ (1 if rng.random() < fl else 0)
                calls.append([idx, bit, fl, sw])
            mol = [sample, junk, calls]
            if cfg['p_dyn_mol'] > 0.0 and rng.random() < cfg['p_dyn_mol']:
                if rng.random() < 0.6:
                    sw_start, sw_end = rng.choice([1, 2]), 4
                else:
                    sw_start, sw_end = 0, rng.choice([2, 3])
            else:
                sw_start, sw_end = 0, 4
            wave_mols_schedule.append((mol, sw_start, sw_end))
            for idx in range(s0, e0 + 1):
                iv_used[idx] += 1

        for fi in focus[:min(3, len(focus))]:
            base_sites[fi]['csq'] = [dict(gene_id=gene_name, biotype='protein_coding',
                                          consequence='frameshift', am_pathogenicity=0.92)]
            base_sites[fi]['af'] = 0.0005
            base_sites[fi]['AC'] = 1
            base_sites[fi]['AF'] = 0.001

        rounds = []
        for w in range(4):
            green = True if (w == 0 or rng.random() < 0.90) else False
            slots = 1 if rng.random() < cfg['p_slot'] else 0
            flip = round(rng.uniform(cfg['assay_flip_min'], cfg['assay_flip_max']), 6)
            ratings = []
            for i in range(n):
                if i in focus_set:
                    if w == 0:
                        ratings.append(['Pathogenic', 1] if rng.random() < 0.65 else ['Unknown', 0])
                    else:
                        prev_r = rounds[w - 1]['ratings'][i]
                        if prev_r[0] == 'Pathogenic' and prev_r[1] < 3 and rng.random() < 0.25:
                            ratings.append(['Pathogenic', prev_r[1] + 1])
                        elif prev_r[0] == 'Unknown' and rng.random() < 0.35:
                            ratings.append(['Pathogenic', 1])
                        else:
                            ratings.append(list(prev_r))
                else:
                    if w == 0:
                        ratings.append(rng.choices([['Unknown', 0], ['Pathogenic', 1], ['Benign', 1]], weights=[0.55, 0.30, 0.15])[0])
                    else:
                        prev_r = rounds[w - 1]['ratings'][i]
                        if prev_r[0] == 'Unknown' and rng.random() < 0.15:
                            ratings.append(['Pathogenic', 1])
                        else:
                            ratings.append(list(prev_r))
            rounds.append(dict(slots=slots, green=green, flip=flip, ratings=ratings))

        # Pre-generate deterministic follow-up draws per site/pair so cohort simulation is 100% deterministic
        # regardless of order timing, while strictly using independent fresh draws per site/order!
        followup_reads_draws = []
        for i in range(n):
            bias, err = base_sites[i]['bias'], base_sites[i]['error']
            zi, di = z[i], d[i]
            carr = (
                1 if (zi == 0 and di == 0) else 0,
                1 if (zi == 1 and di == 0) else 0,
                1 if ((zi == 0 and di == 0 and sm == 1) or (zi == 1 and di == 0 and sf == 1)) else 0,
            )
            ks = []
            for c in carr:
                r = bias if c else err
                ks.append(sum(1 for _ in range(12) if rng.random() < r))
            followup_reads_draws.append(ks)

        # Deterministic per-family RNG seed for linked phase assay draws
        assay_seed = rng.randint(1, 2**31 - 1)
        true_h = 0
        for k, fi in enumerate(focus):
            if z[fi]:
                true_h |= (1 << k)

        out.append(dict(
            fam_id=fam_id,
            chrom=str(rng.randint(1, 22)),
            gene=gene_name,
            affected=affected,
            focus=focus,
            base_sites=base_sites,
            fragments=fragments,
            wave_mols_schedule=wave_mols_schedule,
            rounds=rounds,
            z=z,
            d=d,
            sm=sm,
            sf=sf,
            true_h=true_h,
            followup_reads_draws=followup_reads_draws,
            assay_seed=assay_seed,
        ))
    return out
