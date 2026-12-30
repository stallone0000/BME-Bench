"""Deterministic hidden adversarial audits and 4 scored cohorts strictly from CONTRACT.md."""
from __future__ import annotations
import random


def _base_site(pos, af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.02,
               reads=None, bias=0.48, error=0.01, csq=None):
    if reads is None:
        reads = [[0, 0], [0, 0], [0, 0]]
    if csq is None:
        csq = [dict(gene_id='G1', biotype='protein_coding', consequence='frameshift')]
    return dict(
        pos=pos, af=af, AC=AC, AF=AF, phase=phase, confirmed=confirmed,
        dn=dn, reads=reads, bias=bias, error=error, csq=csq,
    )


def _sample_binom(rng: random.Random, n: int, p: float) -> int:
    if n <= 0:
        return 0
    return sum(1 for _ in range(n) if rng.random() < p)


def _sample_molecule(rng, sample, idxs, Z, D, sm, sf, junk_range, flip_range, sw_range):
    junk = round(rng.uniform(*junk_range), 4) if isinstance(junk_range, tuple) else float(junk_range)
    is_junk = rng.random() < junk
    h = rng.randint(0, 1)
    calls = []
    for c_idx, idx in enumerate(idxs):
        flip = round(rng.uniform(*flip_range), 4) if isinstance(flip_range, tuple) else float(flip_range)
        sw = 0.0 if c_idx == 0 else (round(rng.uniform(*sw_range), 4) if isinstance(sw_range, tuple) else float(sw_range))
        if c_idx > 0 and rng.random() < sw:
            h ^= 1
        if is_junk:
            bit = rng.randint(0, 1)
        else:
            if sample == 'P':
                ta = (1 - Z[idx]) if h == 0 else Z[idx]
            elif sample == 'M':
                ta = 1 if (h == 0 and Z[idx] == 0 and D[idx] == 0) else 0
            elif sample == 'F':
                ta = 1 if (h == 0 and Z[idx] == 1 and D[idx] == 0) else 0
            else:
                ta = 1 if (
                    (h == 0 and Z[idx] == 0 and D[idx] == 0 and sm == 1)
                    or (h == 1 and Z[idx] == 1 and D[idx] == 0 and sf == 1)
                ) else 0
            bit = ta ^ (1 if rng.random() < flip else 0)
        calls.append([idx, bit, flip, sw])
    return [sample, junk, calls]


def build_f2_releases_audit() -> list[tuple[str, dict]]:
    """Adversarial multi-wave audit cases for releases(), annotate(), and candidates()."""
    cases = []

    # 1. Frequency & ClinVar boundary matrix (af=None, af=0.00999, af=0.01, AC=4/5, AF=0.0299/0.03,
    #    Benign 0-star vs 1-star, Pathogenic 0-star AF bypass vs bit 4)
    s = [
        _base_site(100, af=None, AC=4, AF=0.5, csq=[dict(gene_id='G1', biotype='protein_coding', consequence='stop_gained')]),
        _base_site(200, af=0.01, AC=1, AF=0.001, csq=[dict(gene_id='G1', biotype='protein_coding', consequence='frameshift')]),
        _base_site(300, af=0.00999, AC=5, AF=0.03, csq=[dict(gene_id='G1', biotype='protein_coding', consequence='splice_donor')]),
        _base_site(400, af=0.005, AC=5, AF=0.0299, csq=[dict(gene_id='G1', biotype='snRNA', consequence='missense_variant&splice_acceptor')]),
        _base_site(500, af=0.002, AC=2, AF=0.005, csq=[dict(gene_id='G1', biotype='lncRNA', mane_id='NM_001234.5', consequence='missense_variant', am_pathogenicity=0.85)]),
        _base_site(600, af=0.002, AC=2, AF=0.005, csq=[dict(gene_id='G1', biotype='protein_coding', consequence='splice_donor_region_variant', am_pathogenicity=0.8499)]),
    ]
    c1 = dict(
        chrom='2', gene='G1', affected=False, sites=s, fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=1, green=True, ratings=[['Benign', 0], ['Pathogenic', 0], ['Likely Pathogenic', 0], ['Unknown', 0], ['Likely benign', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Benign', 1], ['Pathogenic', 1], ['Likely Pathogenic', 2], ['Pathogenic', 1], ['Likely benign', 1], ['Pathogenic', 1]]),
            dict(slots=1, green=True, ratings=[['Benign', 0], ['Likely Pathogenic', 1], ['Pathogenic', 1], ['Pathogenic', 3], ['Unknown', 0], ['Pathogenic', 2]]),
        ],
    )
    cases.append(('f2_freq_clinvar_csq_boundaries', c1))

    # 2. Bit-1 + bit-1 must NOT qualify; later bit-2/4 gain triggers first release; star downgrade/re-upgrade must NOT re-emit
    s2 = [
        _base_site(100, csq=[dict(gene_id='G2', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.90)]),
        _base_site(200, csq=[dict(gene_id='G2', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.92)]),
        _base_site(300, csq=[dict(gene_id='G2', biotype='other', mane_id='NR_999', consequence='frameshift')]),  # ineligible transcript!
        _base_site(400, csq=[dict(gene_id='OTHER', biotype='protein_coding', consequence='frameshift'),
                             dict(gene_id='G2', biotype='protein_coding', consequence='synonymous_variant')]),  # wrong gene_id
    ]
    c2 = dict(
        chrom='7', gene='G2', affected=True, sites=s2, fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=False, ratings=[['Pathogenic', 3], ['Pathogenic', 3], ['Pathogenic', 3], ['Pathogenic', 3]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
        ],
    )
    cases.append(('f2_bit1_nonqual_green_gap_star_downgrade', c2))

    # 3. Non-propagation of confirmation through phase sets in partners(), plus same/opposite phase set filtering
    s3 = [
        _base_site(100, phase=[10, 0], confirmed='M', csq=[dict(gene_id='G3', biotype='protein_coding', consequence='frameshift')]),
        _base_site(200, phase=[10, 0], confirmed='', csq=[dict(gene_id='G3', biotype='protein_coding', consequence='stop_gained')]),
        _base_site(300, phase=[10, 1], confirmed='', csq=[dict(gene_id='G3', biotype='protein_coding', consequence='splice_donor')]),
        _base_site(400, phase=None, confirmed='M', csq=[dict(gene_id='G3', biotype='protein_coding', consequence='splice_acceptor')]),
        _base_site(500, phase=None, confirmed='F', csq=[dict(gene_id='G3', biotype='protein_coding', consequence='frameshift')]),
    ]
    # Note: (0,1) excluded (same phase set & side), (0,3) excluded (both confirmed M),
    # BUT (1,3) is ALLOWED by partners() because site 1 has confirmed='' (non-propagation!),
    # AND (2,4) is ALLOWED even though site 2 is opposite site 0 (so implied F, same as site 4)!
    c3 = dict(
        chrom='11', gene='G3', affected=False, sites=s3, fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=2, green=True, ratings=[['Unknown', 0]] * 5),
            dict(slots=2, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1]]),
        ],
    )
    cases.append(('f2_partners_phase_and_nonprop_confirm', c3))

    # 4. Per-pair history isolation: site 0 gains bit 4 during round 1 when (0,1) qualifies but (0,2) does NOT;
    #    at round 2, (0,2) qualifies for first time -> emits! At round 3, (0,1) loses & regains at round 4 with no new bit -> no emit!
    s4 = [
        _base_site(100, csq=[dict(gene_id='G4', biotype='protein_coding', consequence='frameshift')]),
        _base_site(200, csq=[dict(gene_id='G4', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.88)]),
        _base_site(300, csq=[dict(gene_id='G4', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.88)]),
    ]
    c4 = dict(
        chrom='15', gene='G4', affected=False, sites=s4, fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0], ['Benign', 2]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Benign', 2]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Benign', 1], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1]]),
            dict(slots=1, green=True, ratings=[['Likely Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1]]),
        ],
    )
    cases.append(('f2_per_pair_history_and_reinstatement', c4))

    # 5. Simultaneous multi-bit & both-endpoint gain emits ONE event; zero-event case (all green=False)
    c5 = dict(
        chrom='19', gene='G5', affected=True,
        sites=[_base_site(100, csq=[dict(gene_id='G5', biotype='protein_coding', consequence='frameshift')]),
               _base_site(200, csq=[dict(gene_id='G5', biotype='protein_coding', consequence='stop_gained')])],
        fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 3], ['Pathogenic', 3]]),
            dict(slots=1, green=True, ratings=[['Pathogenic', 3], ['Likely Pathogenic', 3]]),
        ],
    )
    cases.append(('f2_simultaneous_gain_single_event', c5))

    c6 = dict(
        chrom='22', gene='G6', affected=False,
        sites=[_base_site(100, csq=[dict(gene_id='G6', biotype='protein_coding', consequence='frameshift')]),
               _base_site(200, csq=[dict(gene_id='G6', biotype='protein_coding', consequence='stop_gained')])],
        fragments=[], molecules=[], orders=[],
        rounds=[
            dict(slots=2, green=False, ratings=[['Pathogenic', 2], ['Pathogenic', 2]]),
            dict(slots=2, green=False, ratings=[['Pathogenic', 3], ['Pathogenic', 3]]),
        ],
    )
    cases.append(('f2_all_unapproved_empty_events', c6))

    # 6. Prefix causality series (same underlying 5-round history truncated to prefixes 1..5)
    rng = random.Random(20261001)
    for k in range(3):
        n = 6
        g = f'GC{k}'
        sites = []
        for i in range(n):
            csq = [dict(gene_id=g, biotype='protein_coding',
                        consequence=rng.choice(['frameshift', 'missense_variant', 'splice_donor']),
                        am_pathogenicity=rng.choice([0.5, 0.85, 0.92]))]
            sites.append(_base_site(100 + 100 * i, af=rng.choice([None, 0.002, 0.009, 0.015]),
                                    AC=rng.choice([1, 4, 5]), AF=rng.choice([0.005, 0.029, 0.05]), csq=csq))
        full_rounds = []
        for w in range(5):
            ratings = [[rng.choice(['Unknown', 'Pathogenic', 'Likely Pathogenic', 'Benign', 'Likely benign']),
                        rng.randint(0, 3)] for _ in range(n)]
            full_rounds.append(dict(slots=rng.randint(0, 2), green=rng.choice([True, True, False]), ratings=ratings))
        for plen in (1, 3, 5):
            cases.append((
                f'f2_prefix_causality_{k}_len{plen}',
                dict(chrom=str(1 + k), gene=g, affected=bool(k % 2), sites=sites,
                     fragments=[], molecules=[], orders=[[] for _ in range(plen - 1)],
                     rounds=full_rounds[:plen]),
            ))

    return cases


def build_f3_exact_and_invariants_audit() -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """Return (exact_bf_cases [U<=6], large_stress_cases [N=40..56])."""
    rng = random.Random(20262002)
    exact_cases = []

    def make_exact_case(name, n, u, affected, force_zero_depth=False, error_free=False,
                        high_depth=False, sample_filter=None, empty_pairs=False,
                        phase_confirm_prop=False, dn_val=None):
        sm, sf = rng.randint(0, 1), rng.randint(0, 1)
        Z = [rng.randint(0, 1) for _ in range(n)]
        dn_list = [dn_val if dn_val is not None else rng.choice([0.0, 0.02, 0.08, 0.2]) for _ in range(n)]
        D = [1 if rng.random() < dn else 0 for dn in dn_list]
        unconf_set = set(rng.sample(range(n), u))
        if phase_confirm_prop and n >= 4:
            # Ensure site 0 confirmed, sites 1,2 unconfirmed in same phase set
            unconf_set.discard(0)
            unconf_set.add(1)
            unconf_set.add(2)
            while len(unconf_set) > u:
                rem = [x for x in unconf_set if x not in (1, 2)]
                unconf_set.remove(rem[0])
        confirmed = []
        for i in range(n):
            if i in unconf_set:
                confirmed.append('')
            else:
                D[i] = 0
                confirmed.append('M' if Z[i] == 0 else 'F')

        ov = [0] * n
        def can_add(a, b):
            return all(ov[k] < 6 for k in range(a, b + 1))
        def add_iv(a, b):
            for k in range(a, b + 1):
                ov[k] += 1

        phase = [None] * n
        sid = 1
        if phase_confirm_prop and n >= 4:
            orient = rng.randint(0, 1)
            for k in (0, 1, 2):
                phase[k] = [sid, Z[k] ^ orient]
            add_iv(0, 2)
            sid += 1
        elif n >= 3 and rng.random() < 0.7:
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, min(6, n - 1 - a)))
            if can_add(a, b):
                mems = sorted({a, b} | {k for k in range(a + 1, b) if rng.random() < 0.4})
                orient = rng.randint(0, 1)
                for k in mems:
                    phase[k] = [sid, Z[k] ^ orient]
                add_iv(a, b)
                sid += 1

        sites = []
        g = 'GE'
        for i in range(n):
            bias = round(rng.uniform(0.35, 0.65), 4)
            err = round(rng.uniform(0.005, 0.05), 4)
            reads = []
            for s_idx in range(3):
                if force_zero_depth:
                    d = 0
                elif high_depth:
                    d = rng.choice([180, 220, 250])
                else:
                    d = rng.choice([0, 0, 2, 6, 15, 40])
                if s_idx == 0:
                    car = (Z[i] == 0 and D[i] == 0)
                elif s_idx == 1:
                    car = (Z[i] == 1 and D[i] == 0)
                else:
                    car = (D[i] == 0 and ((Z[i] == 0 and sm == 1) or (Z[i] == 1 and sf == 1)))
                p = bias if car else err
                k = _sample_binom(rng, d, p)
                reads.append([d, k])
            csq = [dict(gene_id=g, biotype='protein_coding', consequence='frameshift')] if i < 8 else []
            sites.append(_base_site(100 + 60 * i, phase=phase[i], confirmed=confirmed[i],
                                    dn=dn_list[i], reads=reads, bias=bias, error=err, csq=csq))

        fragments = []
        for _ in range(4):
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, min(6, n - 1 - a)))
            if not can_add(a, b):
                continue
            idxs = sorted({a, b} | {k for k in range(a + 1, b) if rng.random() < 0.5})[:7]
            a, b = idxs[0], idxs[-1]
            junk = 0.0 if error_free else round(rng.uniform(0.0, 0.35), 4)
            is_junk = rng.random() < junk
            copy = rng.randint(0, 1)
            calls = []
            for idx in idxs:
                flip = 0.0 if error_free else round(rng.uniform(0.0, 0.2), 4)
                if is_junk:
                    bit = rng.randint(0, 1)
                else:
                    ta = (1 - Z[idx]) if copy == 0 else Z[idx]
                    bit = ta ^ (1 if rng.random() < flip else 0)
                calls.append([idx, bit, flip])
            fragments.append([junk, calls])
            add_iv(a, b)

        molecules = []
        samples_pool = [sample_filter] if sample_filter else ['P', 'M', 'F', 'S']
        for _ in range(5):
            a = rng.randint(0, n - 2)
            b = rng.randint(a + 1, n - 1)
            if not can_add(a, b):
                continue
            idxs = sorted({a, b} | {k for k in range(a + 1, b) if rng.random() < 0.6})
            sample = rng.choice(samples_pool)
            jr = 0.0 if error_free else (0.0, 0.35)
            fr = 0.0 if error_free else (0.0, 0.18)
            sr = 0.0 if error_free else (0.0, 0.35)
            mol = _sample_molecule(rng, sample, idxs, Z, D, sm, sf, jr, fr, sr)
            molecules.append(mol)
            add_iv(a, b)

        rounds = [dict(slots=1, green=(not empty_pairs), ratings=[['Unknown', 0]] * n)]
        return (name, dict(chrom='3', gene=g, affected=affected, sites=sites,
                           fragments=fragments, molecules=molecules, orders=[], rounds=rounds))

    # Targeted edge cases
    exact_cases.append(make_exact_case('f3_zero_depth_prior_unaffected', 4, 4, False, force_zero_depth=True))
    exact_cases.append(make_exact_case('f3_zero_depth_prior_affected', 4, 4, True, force_zero_depth=True))
    exact_cases.append(make_exact_case('f3_error_free_all_samples_unaffected', 6, 6, False, error_free=True))
    exact_cases.append(make_exact_case('f3_error_free_all_samples_affected', 6, 6, True, error_free=True))
    exact_cases.append(make_exact_case('f3_dn_zero_boundary', 6, 6, False, dn_val=0.0))
    exact_cases.append(make_exact_case('f3_dn_max_0p2_boundary', 6, 6, True, dn_val=0.2))
    exact_cases.append(make_exact_case('f3_phase_confirm_propagation', 6, 4, False, phase_confirm_prop=True))
    exact_cases.append(make_exact_case('f3_max_depth_250_stability', 6, 6, False, high_depth=True))
    exact_cases.append(make_exact_case('f3_empty_pairs_returns_all_origins', 5, 5, True, empty_pairs=True))
    exact_cases.append(make_exact_case('f3_56_sites_with_6_unconfirmed', 56, 6, False))
    exact_cases.append(make_exact_case('f3_56_sites_with_5_unconfirmed_affected', 56, 5, True))

    # Single-sample molecule isolation cases (P, M, F, S) x (affected False/True)
    for smp in ('P', 'M', 'F', 'S'):
        for aff in (False, True):
            exact_cases.append(make_exact_case(f'f3_mol_{smp}_aff{int(aff)}', 6, 6, aff, sample_filter=smp))

    # Library withdrawal / replacement pair (same block with different molecule lists)
    nm, base_c = make_exact_case('f3_lib_wave0', 6, 6, False)
    exact_cases.append((nm, base_c))
    c_withdrawn = dict(base_c, molecules=base_c['molecules'][:1],
                       rounds=base_c['rounds'] + [dict(slots=1, green=True, ratings=[['Unknown', 0]] * 6)],
                       orders=[[]])
    exact_cases.append(('f3_lib_wave1_withdrawn', c_withdrawn))

    # 20 general randomized U<=6 multi-mechanism exact posterior cases
    for idx in range(20):
        n = rng.choice([2, 3, 5, 6, 10, 18])
        u = min(n, rng.randint(1, 6))
        exact_cases.append(make_exact_case(f'f3_exact_mix_{idx:02d}', n, u, bool(idx % 2)))

    # 15 Large-block (N=40..56, overlap up to 6, high depth) numerical stability & consistency stress cases
    large_cases = []
    for idx in range(15):
        n = rng.randint(40, 56)
        sm, sf = rng.randint(0, 1), rng.randint(0, 1)
        Z = [rng.randint(0, 1) for _ in range(n)]
        dn_list = [round(rng.uniform(0.0, 0.2), 4) for _ in range(n)]
        D = [1 if rng.random() < dn else 0 for dn in dn_list]
        confirmed = ['' if (D[i] == 1 or rng.random() > 0.08) else ('M' if Z[i] == 0 else 'F') for i in range(n)]
        ov = [0] * n
        def can_add_l(a, b):
            return all(ov[k] < 6 for k in range(a, b + 1))
        def add_iv_l(a, b):
            for k in range(a, b + 1):
                ov[k] += 1
        phase = [None] * n
        sid = 1
        for _ in range(4):
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, 6))
            if phase[a] is None and phase[b] is None and can_add_l(a, b):
                mems = sorted([a, b] + [k for k in range(a + 1, b) if phase[k] is None and rng.random() < 0.4])
                orient = rng.randint(0, 1)
                for k in mems:
                    phase[k] = [sid, Z[k] ^ orient]
                add_iv_l(a, b)
                sid += 1
        sites = []
        g = f'GL{idx}'
        cand_set = set(rng.sample(range(n), 8))
        for i in range(n):
            bias = round(rng.uniform(0.35, 0.6), 4)
            err = round(rng.uniform(0.005, 0.04), 4)
            reads = []
            for s_idx in range(3):
                d = rng.choice([0, 0, 5, 20, 120, 250] if idx < 5 else [0, 0, 2, 8, 25])
                if s_idx == 0:
                    car = (Z[i] == 0 and D[i] == 0)
                elif s_idx == 1:
                    car = (Z[i] == 1 and D[i] == 0)
                else:
                    car = (D[i] == 0 and ((Z[i] == 0 and sm == 1) or (Z[i] == 1 and sf == 1)))
                p = bias if car else err
                reads.append([d, _sample_binom(rng, d, p)])
            csq = [dict(gene_id=g, biotype='protein_coding', consequence='frameshift')] if i in cand_set else []
            sites.append(_base_site(1000 + 200 * i, phase=phase[i], confirmed=confirmed[i],
                                    dn=dn_list[i], reads=reads, bias=bias, error=err, csq=csq))
        fragments = []
        for _ in range(8):
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, 6))
            if not can_add_l(a, b):
                continue
            idxs = sorted({a, b} | {k for k in range(a + 1, b) if rng.random() < 0.5})[:7]
            a, b = idxs[0], idxs[-1]
            junk = round(rng.uniform(0.02, 0.25), 4)
            is_junk = rng.random() < junk
            copy = rng.randint(0, 1)
            calls = []
            for c_i in idxs:
                flip = round(rng.uniform(0.01, 0.08), 4)
                ta = (1 - Z[c_i]) if copy == 0 else Z[c_i]
                bit = rng.randint(0, 1) if is_junk else (ta ^ (1 if rng.random() < flip else 0))
                calls.append([c_i, bit, flip])
            fragments.append([junk, calls])
            add_iv_l(a, b)
        molecules = []
        for _ in range(18):
            a = rng.randint(0, n - 8)
            b = rng.randint(a + 7, n - 1)
            if not can_add_l(a, b):
                continue
            idxs = sorted({a, b} | {k for k in range(a + 1, b) if rng.random() < 0.45})
            sample = rng.choice(['P', 'M', 'F', 'S'])
            mol = _sample_molecule(rng, sample, idxs, Z, D, sm, sf, (0.02, 0.25), (0.01, 0.08), (0.02, 0.30))
            molecules.append(mol)
            add_iv_l(a, b)
        large_cases.append((
            f'f3_large_stress_{idx:02d}_n{n}',
            dict(chrom=str(1 + (idx % 22)), gene=g, affected=bool(idx % 2), sites=sites,
                 fragments=fragments, molecules=molecules, orders=[],
                 rounds=[dict(slots=2, green=True, ratings=[['Unknown', 0]] * n)]),
        ))

    return exact_cases, large_cases


def build_f4_dispatch_audit() -> list[tuple[str, dict]]:
    """Adversarial dispatch cases testing slots, green=False, ticket gaps, non-greedy matching, tie-breaks."""
    cases = []

    # 1. Exact symmetric tie-break (4 identical zero-depth sites -> identical q -> lex smallest disjoint pairs [[0,1],[2,3]])
    s1 = [_base_site(100 + 50 * i, dn=0.0, csq=[dict(gene_id='GD1', biotype='protein_coding', consequence='frameshift')]) for i in range(4)]
    cases.append(('f4_exact_tiebreak_slots2', dict(
        chrom='1', gene='GD1', affected=False, sites=s1, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=2, green=True, ratings=[['Unknown', 0]] * 4)],
    )))

    # 2. Slots = 0 and green = False must return []
    cases.append(('f4_slots_zero', dict(
        chrom='1', gene='GD1', affected=False, sites=s1, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=0, green=True, ratings=[['Unknown', 0]] * 4)],
    )))
    cases.append(('f4_unapproved_green_false', dict(
        chrom='1', gene='GD1', affected=False, sites=s1, fragments=[], molecules=[], orders=[[]],
        rounds=[
            dict(slots=2, green=True, ratings=[['Unknown', 0]] * 4),
            dict(slots=2, green=False, ratings=[['Pathogenic', 2]] * 4),
        ],
    )))

    # 3. Non-greedy 2-edge maximum-weight matching trap:
    #    4 sites: (0,1), (1,2), (2,3) eligible.
    #    Make site 1 & 2 have bit 4 (b=2 for (1,2) -> weight factor 3x), while sites 0 & 3 lack bit 4 (b=1 for (0,1) and (2,3) -> factor 2x each).
    #    With identical q (zero depth, dn=0):
    #      Greedy picks (1,2) alone -> weight 3*W! (consumes both 1 and 2, blocking (0,1) and (2,3)!)
    #      Optimal picks [(0,1), (2,3)] -> weight 2*W + 2*W = 4*W > 3*W!!
    s3 = [
        _base_site(100, dn=0.0, csq=[dict(gene_id='GD3', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.9)]),
        _base_site(200, dn=0.0, csq=[dict(gene_id='GD3', biotype='protein_coding', consequence='frameshift')]),
        _base_site(300, dn=0.0, csq=[dict(gene_id='GD3', biotype='protein_coding', consequence='frameshift')]),
        _base_site(400, dn=0.0, csq=[dict(gene_id='GD3', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.9)]),
    ]
    # Exclude (0,3) by putting 0 and 3 in same phase set side 0! And exclude (0,2), (1,3) by confirmed? Even simpler:
    # Site 0 confirmed M, site 3 confirmed M (so (0,3) excluded!), wait: we want (0,1) and (2,3) allowed, and (0,2) and (1,3) excluded or lower!
    # Wait: if (0,2) has b=1 and (1,3) has b=1, then [(0,1),(2,3)] AND [(0,2),(1,3)] both have 4*W, and lex smallest is [[0,1],[2,3]]!
    # That tests BOTH non-greedy matching (4W > 3W) AND lex tie-break ([[0,1],[2,3]] < [[0,2],[1,3]]) simultaneously!!
    cases.append(('f4_nongreedy_matching_and_tiebreak', dict(
        chrom='4', gene='GD3', affected=False, sites=s3, fragments=[], molecules=[], orders=[],
        rounds=[dict(slots=2, green=True, ratings=[['Unknown', 0], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]])],
    )))

    # 4. Prior order material consumption across waves (orders=[[0, 1]] blocks sites 0 and 1 permanently)
    cases.append(('f4_prior_order_consumption', dict(
        chrom='5', gene='GD3', affected=False, sites=s3, fragments=[], molecules=[], orders=[[[0, 1]]],
        rounds=[
            dict(slots=1, green=True, ratings=[['Unknown', 0], ['Pathogenic', 1], ['Pathogenic', 1], ['Unknown', 0]]),
            dict(slots=2, green=True, ratings=[['Pathogenic', 2], ['Pathogenic', 2], ['Pathogenic', 2], ['Pathogenic', 2]]),
        ],
    )))

    # 5. Ticket expiration at t-3 vs consecutive group gap <= 2 (events at [0, 2] at t=3 => f=0, wait=4)
    #    vs gap > 2 (events at [0, 3] at t=3 => f=3, wait=1), across green=False wave!
    s5 = [
        _base_site(100, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
        _base_site(200, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
        _base_site(300, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
        _base_site(400, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
        _base_site(500, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
        _base_site(600, dn=0.0, csq=[dict(gene_id='GD5', biotype='protein_coding', consequence='frameshift')]),
    ]
    # Wave 0: all 6 qualify with Unknown 0.
    # Wave 1: green=False (counts toward time!)
    # Wave 2: green=True, site 0 gets Pathogenic 1 -> (0,1), (0,2), ... emit at wave 2 -> consecutive with wave 0 (gap 2 <= 2 -> f=0!)
    # Wave 3: green=True, site 4 gets Pathogenic 1 -> (4,5) emits at wave 3 (gap 3 > 2 -> f=3, wait=1!),
    #         while (2,3) had last event at wave 0 (t-3 -> EXPIRED!),
    #         and (0,1) has events [0, 2] -> open at t=3 with f=0 (wait = 3-0+1 = 4)!
    cases.append(('f4_ticket_gap_le2_vs_gt2_and_t3_expiry', dict(
        chrom='6', gene='GD5', affected=False, sites=s5, fragments=[], molecules=[],
        orders=[[], [], []],
        rounds=[
            dict(slots=0, green=True, ratings=[['Unknown', 0]] * 6),
            dict(slots=0, green=False, ratings=[['Unknown', 0]] * 6),
            dict(slots=0, green=True, ratings=[['Pathogenic', 1]] + [['Unknown', 0]] * 5),
            dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0], ['Pathogenic', 1], ['Unknown', 0]]),
        ],
    )))

    # 6. Final wave (wave 4 of 5) ordering still required + site disqualified NOW cannot be ordered even with recent event
    cases.append(('f4_final_wave_and_disqualified_now', dict(
        chrom='8', gene='GD5', affected=True, sites=s5[:4], fragments=[], molecules=[],
        orders=[[], [], [], []],
        rounds=[
            dict(slots=0, green=True, ratings=[['Unknown', 0]] * 4),
            dict(slots=0, green=True, ratings=[['Unknown', 0]] * 4),
            dict(slots=0, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
            dict(slots=0, green=True, ratings=[['Pathogenic', 2], ['Unknown', 0], ['Pathogenic', 1], ['Unknown', 0]]),
            dict(slots=2, green=True, ratings=[['Benign', 2], ['Unknown', 0], ['Pathogenic', 1], ['Unknown', 0]]),
        ],
    )))

    # 7. Binary64 priority & q-uncertainty weighting (intermediate q ~ 0.5 beats certain q ~ 0.0 or 1.0)
    rng = random.Random(20263003)
    for idx in range(10):
        n = 6
        g = f'GDR{idx}'
        sites = []
        Z = [rng.randint(0, 1) for _ in range(n)]
        for i in range(n):
            d = rng.choice([0, 2, 10, 40])
            b, e = 0.48, 0.015
            km = _sample_binom(rng, d, b if Z[i] == 0 else e)
            kf = _sample_binom(rng, d, b if Z[i] == 1 else e)
            ks = _sample_binom(rng, rng.choice([0, 4, 15]), b if (Z[i] == 0) else e)
            sites.append(_base_site(100 + 80 * i, dn=0.03, reads=[[d, km], [d, kf], [d if d <= 15 else 8, min(ks, d if d <= 15 else 8)]],
                                    bias=b, error=e, csq=[dict(gene_id=g, biotype='protein_coding', consequence='frameshift')]))
        n_rnds = rng.randint(2, 5)
        rnds = []
        for w in range(n_rnds):
            ratings = [[rng.choice(['Unknown', 'Pathogenic', 'Likely Pathogenic', 'Likely benign']),
                        rng.randint(0, 3)] for _ in range(n)]
            rnds.append(dict(slots=rng.choice([1, 2]), green=(w == n_rnds - 1 or rng.random() < 0.7), ratings=ratings))
        prior_orders = []
        used = set()
        for w in range(n_rnds - 1):
            if rng.random() < 0.35 and len(used) <= 2:
                avail = [i for i in range(n) if i not in used]
                a, b_i = sorted(rng.sample(avail, 2))
                prior_orders.append([[a, b_i]])
                used.update((a, b_i))
            else:
                prior_orders.append([])
        cases.append((
            f'f4_random_dispatch_{idx:02d}',
            dict(chrom=str(1 + idx), gene=g, affected=bool(idx % 2), sites=sites,
                 fragments=[], molecules=[], orders=prior_orders, rounds=rnds),
        ))

    return cases


# Calibrated scored cohort configs (1,650 families x 4 waves each, strictly obeying CONTRACT.md)
COHORT_CONFIGS = {
    'A': dict(
        seed=20260701,
        n_min=16, n_max=26, p_long_block=0.08, n_long_min=36, n_long_max=48,
        p_affected=0.04, dn_range=(0.02, 0.06), p_confirmed=0.09,
        n_phase_sets=1, n_frags=1, frag_junk=(0.04, 0.14), frag_flip=(0.015, 0.05),
        n_mols=11, mol_span_min=10, mol_span_max=22, mol_density=0.53,
        mol_sample_weights=(0.15, 0.35, 0.35, 0.15),
        mol_junk=(0.05, 0.16), mol_flip=(0.012, 0.042), mol_switch=(0.06, 0.18),
        p_mol_persist=0.70, p_mol_added=0.20,
        bias_range=(0.40, 0.55), err_range=(0.006, 0.022),
        parent_depths=[0, 0, 2, 4, 6, 9, 12, 15], sib_depths=[0, 0, 0, 0, 1, 2, 4, 6],
        cand_min=4, cand_max=7, slots_choices=[1, 2, 2],
        p_w0_not_green=0.05, p_not_green=0.10, p_upgrade=0.15, p_benign=0.05,
    ),
    'B': dict(
        seed=20260702,
        n_min=18, n_max=30, p_long_block=0.10, n_long_min=40, n_long_max=56,
        p_affected=0.28, dn_range=(0.07, 0.19), p_confirmed=0.06,
        n_phase_sets=2, n_frags=4, frag_junk=(0.08, 0.24), frag_flip=(0.015, 0.055),
        n_mols=15, mol_span_min=11, mol_span_max=28, mol_density=0.56,
        mol_sample_weights=(0.24, 0.30, 0.30, 0.16),
        mol_junk=(0.10, 0.30), mol_flip=(0.012, 0.045), mol_switch=(0.12, 0.30),
        p_mol_persist=0.72, p_mol_added=0.18,
        bias_range=(0.39, 0.54), err_range=(0.008, 0.03),
        parent_depths=[0, 0, 0, 1, 2, 4, 6, 9, 11, 13], sib_depths=[0, 0, 0, 1, 2, 4, 6, 8],
        cand_min=4, cand_max=7, slots_choices=[0, 1, 2],
        p_w0_not_green=0.10, p_not_green=0.15, p_upgrade=0.18, p_benign=0.08,
    ),
    'C': dict(
        seed=20260703,
        n_min=18, n_max=30, p_long_block=0.10, n_long_min=40, n_long_max=54,
        p_affected=0.28, dn_range=(0.035, 0.12), p_confirmed=0.06,
        n_phase_sets=2, n_frags=3, frag_junk=(0.04, 0.16), frag_flip=(0.012, 0.045),
        n_mols=14, mol_span_min=11, mol_span_max=26, mol_density=0.55,
        mol_sample_weights=(0.16, 0.26, 0.26, 0.32),
        mol_junk=(0.05, 0.18), mol_flip=(0.012, 0.045), mol_switch=(0.10, 0.24),
        p_mol_persist=0.72, p_mol_added=0.18,
        bias_range=(0.40, 0.54), err_range=(0.007, 0.026),
        parent_depths=[0, 0, 0, 1, 3, 5, 8, 11, 13], sib_depths=[0, 0, 0, 1, 2, 4, 6, 8],
        cand_min=4, cand_max=7, slots_choices=[1, 1, 2],
        p_w0_not_green=0.08, p_not_green=0.12, p_upgrade=0.15, p_benign=0.06,
    ),
    'D': dict(
        seed=20260704,
        n_min=16, n_max=28, p_long_block=0.10, n_long_min=38, n_long_max=52,
        p_affected=0.20, dn_range=(0.035, 0.12), p_confirmed=0.08,
        n_phase_sets=1, n_frags=3, frag_junk=(0.05, 0.18), frag_flip=(0.012, 0.045),
        n_mols=15, mol_span_min=11, mol_span_max=26, mol_density=0.56,
        mol_sample_weights=(0.24, 0.28, 0.28, 0.20),
        mol_junk=(0.08, 0.25), mol_flip=(0.012, 0.045), mol_switch=(0.18, 0.36),
        p_mol_persist=0.68, p_mol_added=0.20,
        bias_range=(0.40, 0.54), err_range=(0.007, 0.026),
        parent_depths=[0, 0, 0, 2, 5, 8, 11, 15], sib_depths=[0, 0, 0, 1, 2, 4, 6, 8],
        cand_min=4, cand_max=7, slots_choices=[1, 2, 2],
        p_w0_not_green=0.15, p_not_green=0.25, p_upgrade=0.25, p_benign=0.10,
    ),
}


def generate_cohort(name: str, n_families: int = 1650) -> list[dict]:
    cfg = COHORT_CONFIGS[name]
    rng = random.Random(cfg['seed'])
    families = []
    for fam_idx in range(n_families):
        if rng.random() < cfg['p_long_block']:
            n = rng.randint(cfg['n_long_min'], cfg['n_long_max'])
        else:
            n = rng.randint(cfg['n_min'], cfg['n_max'])
        chrom = str(rng.randint(1, 22))
        gene = f"G{name}{fam_idx % 97}"
        affected = rng.random() < cfg['p_affected']

        sm = rng.randint(0, 1)
        sf = rng.randint(0, 1)
        Z = [rng.randint(0, 1) for _ in range(n)]
        dn_list = [round(rng.uniform(*cfg['dn_range']), 4) for _ in range(n)]
        D = [1 if rng.random() < dn else 0 for dn in dn_list]

        confirmed = [''] * n
        for i in range(n):
            if D[i] == 0 and rng.random() < cfg['p_confirmed']:
                confirmed[i] = 'M' if Z[i] == 0 else 'F'

        ov = [0] * n
        def can_add(a, b, limit=6):
            return all(ov[k] < limit for k in range(a, b + 1))
        def add_iv(a, b):
            for k in range(a, b + 1):
                ov[k] += 1

        phase = [None] * n
        sid = 1
        for _ in range(cfg['n_phase_sets']):
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, 6))
            if phase[a] is not None or phase[b] is not None:
                continue
            if not can_add(a, b, limit=5):
                continue
            mems = [a, b] + [k for k in range(a + 1, b) if phase[k] is None and rng.random() < 0.35]
            mems.sort()
            orient = rng.randint(0, 1)
            for k in mems:
                phase[k] = [sid, Z[k] ^ orient]
            add_iv(a, b)
            sid += 1

        fragments = []
        for _ in range(cfg['n_frags']):
            a = rng.randint(0, n - 2)
            b = min(n - 1, a + rng.randint(1, 6))
            if not can_add(a, b, limit=5):
                continue
            idxs = sorted([a, b] + [k for k in range(a + 1, b) if rng.random() < 0.55])[:7]
            a, b = idxs[0], idxs[-1]
            junk = round(rng.uniform(*cfg['frag_junk']), 4)
            is_junk = rng.random() < junk
            copy = rng.randint(0, 1)
            calls = []
            for idx in idxs:
                flip = round(rng.uniform(*cfg['frag_flip']), 4)
                ta = (1 - Z[idx]) if copy == 0 else Z[idx]
                bit = rng.randint(0, 1) if is_junk else (ta ^ (1 if rng.random() < flip else 0))
                calls.append([idx, bit, flip])
            fragments.append([junk, calls])
            add_iv(a, b)

        wave_mols = [[] for _ in range(4)]
        wave_ov = [list(ov) for _ in range(4)]
        def can_add_waves(a, b, ws):
            return all(wave_ov[w][k] < 6 for w in ws for k in range(a, b + 1))
        def add_mol_waves(mol, a, b, ws):
            for w in ws:
                wave_mols[w].append(mol)
                for k in range(a, b + 1):
                    wave_ov[w][k] += 1

        n_mols = cfg['n_mols'] + (4 if n >= 32 else 0)
        for _ in range(n_mols):
            span_min = min(n - 1, cfg['mol_span_min'])
            span_max = min(n - 1, cfg['mol_span_max'])
            span = rng.randint(span_min, max(span_min, span_max))
            a = rng.randint(0, n - 1 - span)
            b = a + span
            r_life = rng.random()
            if r_life < cfg['p_mol_persist']:
                ws = [0, 1, 2, 3]
            elif r_life < cfg['p_mol_persist'] + cfg['p_mol_added']:
                ws = list(range(rng.choice([1, 2]), 4))
            else:
                ws = list(range(0, rng.choice([1, 2])))
            if not can_add_waves(a, b, ws):
                continue
            idxs = sorted([a, b] + [k for k in range(a + 1, b) if rng.random() < cfg['mol_density']])
            sample = rng.choices(['P', 'M', 'F', 'S'], weights=cfg['mol_sample_weights'])[0]
            mol = _sample_molecule(rng, sample, idxs, Z, D, sm, sf,
                                   cfg['mol_junk'], cfg['mol_flip'], cfg['mol_switch'])
            add_mol_waves(mol, a, b, ws)

        pos = 1000
        sites = []
        followup_draws = []
        n_cand = min(n, rng.randint(cfg['cand_min'], cfg['cand_max']))
        cand_sites = set(rng.sample(range(n), n_cand))

        for i in range(n):
            pos += rng.randint(40, 600)
            bias = round(rng.uniform(*cfg['bias_range']), 4)
            err = round(rng.uniform(*cfg['err_range']), 4)
            reads = []
            fdraw = []
            for s_idx in range(3):
                d = rng.choice(cfg['parent_depths'] if s_idx < 2 else cfg['sib_depths'])
                if s_idx == 0:
                    car = (Z[i] == 0 and D[i] == 0)
                elif s_idx == 1:
                    car = (Z[i] == 1 and D[i] == 0)
                else:
                    car = (D[i] == 0 and ((Z[i] == 0 and sm == 1) or (Z[i] == 1 and sf == 1)))
                p = bias if car else err
                reads.append([d, _sample_binom(rng, d, p)])
                fdraw.append(_sample_binom(rng, 12, p))
            followup_draws.append(fdraw)

            if i in cand_sites:
                af = round(rng.uniform(0.0, 0.006), 5)
                ac = rng.randint(1, 3)
                caf = round(rng.uniform(0.001, 0.02), 4)
                role = rng.random()
                if role < 0.45:
                    csq = [dict(gene_id=gene, biotype='protein_coding',
                                consequence=rng.choice(['frameshift', 'stop_gained', 'splice_donor', 'splice_acceptor']))]
                elif role < 0.85:
                    csq = [dict(gene_id=gene, biotype='protein_coding',
                                consequence='missense_variant', am_pathogenicity=round(rng.uniform(0.86, 0.99), 3))]
                else:
                    csq = [dict(gene_id=gene, biotype='protein_coding',
                                consequence='missense_variant', am_pathogenicity=0.45)]
            else:
                af = 0.05
                ac = 20
                caf = 0.08
                csq = [dict(gene_id=gene, biotype='protein_coding',
                            consequence='synonymous_variant', am_pathogenicity=0.1)]

            sites.append(dict(
                pos=pos, af=af, AC=ac, AF=caf, phase=phase[i], confirmed=confirmed[i],
                dn=dn_list[i], reads=reads, bias=bias, error=err, csq=csq,
            ))

        rounds = []
        cur_ratings = [['Unknown', 0] for _ in range(n)]
        for i in cand_sites:
            if rng.random() < 0.35:
                cur_ratings[i] = [rng.choice(['Pathogenic', 'Likely Pathogenic']), rng.choice([1, 2])]
        for w in range(4):
            green = True if (w == 0 and rng.random() > cfg['p_w0_not_green']) else (rng.random() > cfg['p_not_green'])
            slots = rng.choice(cfg['slots_choices'])
            if w > 0:
                new_r = [list(x) for x in cur_ratings]
                for i in cand_sites:
                    r = rng.random()
                    if r < cfg['p_upgrade']:
                        st = min(3, new_r[i][1] + 1) if 'Pathogenic' in new_r[i][0] else rng.choice([1, 2])
                        new_r[i] = [rng.choice(['Pathogenic', 'Likely Pathogenic']), st]
                    elif r < cfg['p_upgrade'] + cfg['p_benign']:
                        new_r[i] = ['Likely benign', 1]
                cur_ratings = new_r
            rounds.append(dict(slots=slots, green=green, ratings=[list(x) for x in cur_ratings]))

        families.append(dict(
            chrom=chrom, gene=gene, affected=affected, sites=sites,
            fragments=fragments, wave_mols=wave_mols, rounds=rounds,
            followup_draws=followup_draws, Z=Z, D=D, sm=sm, sf=sf,
        ))
    return families
