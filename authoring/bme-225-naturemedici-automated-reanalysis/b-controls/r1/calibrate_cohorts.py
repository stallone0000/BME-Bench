"""Independent cohort generator & calibration harness for Role B (strictly from CONTRACT.md)."""
from __future__ import annotations
import math
import random
import time
import numpy as np
from ref_solver import exact_dp_estimate, ref_releases, ref_dispatch

CEILINGS = {
    'A': dict(origin=0.0267, spurious=0.0418, missed=0.0416, segregation=0.0392, review=0.1287),
    'B': dict(origin=0.0669, spurious=0.0959, missed=0.0944, segregation=0.0708, review=0.2342),
    'C': dict(origin=0.0477, spurious=0.0702, missed=0.0689, segregation=0.0489, review=0.1620),
    'D': dict(origin=0.0454, spurious=0.0652, missed=0.0646, segregation=0.0522, review=0.1738),
    'Pooled': dict(origin=0.0452, spurious=0.0685, missed=0.0673, segregation=0.0528, review=0.1741),
}

def _annotate_round(case, rnd):
    gene = case['gene']
    labels = []
    crit = {'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'}
    for site, (status, stars) in zip(case['sites'], rnd['ratings']):
        low = status.lower()
        patho = 'pathogenic' in low
        conf_benign = ('benign' in low) and stars > 0
        pop_ok = patho or (site['af'] or 0.0) < 0.01
        ac = site.get('AC') or 0
        af = site.get('AF') or 0.0
        ac_ok = patho or (ac <= 4 or af < 0.03)
        if conf_benign or not pop_ok or not ac_ok:
            labels.append(0)
            continue
        csqs = [c for c in site['csq'] if c['gene_id'] == gene and (c['biotype'] in ('protein_coding', 'snRNA') or 'NM' in c.get('mane_id', ''))]
        high = int(any(crit & set(c['consequence'].split('&')) for c in csqs))
        supp = int(any((c.get('am_pathogenicity') or 0.0) >= 0.85 for c in csqs))
        plp = int(patho and stars > 0)
        labels.append(supp | (high << 1) | (plp << 2))
    return labels


def _candidates(case):
    sites = case['sites']
    n = len(sites)
    out = []
    for i in range(n):
        pi = sites[i]['phase']
        ci = sites[i]['confirmed']
        for j in range(i + 1, n):
            pj = sites[j]['phase']
            cj = sites[j]['confirmed']
            if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] == pj[1]:
                continue
            if ci and ci == cj:
                continue
            out.append((i, j))
    return out


def _sample_binom(rng, n, p):
    if n <= 0:
        return 0
    return sum(1 for _ in range(n) if rng.random() < p)


def _sample_molecule(rng, sample, idxs, Z, D, sm, sf, junk_range, flip_range, sw_range):
    junk = round(rng.uniform(*junk_range), 4)
    is_junk = rng.random() < junk
    h = rng.randint(0, 1)
    calls = []
    for c_idx, idx in enumerate(idxs):
        flip = round(rng.uniform(*flip_range), 4)
        sw = 0.0 if c_idx == 0 else round(rng.uniform(*sw_range), 4)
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
                ta = 1 if ((h == 0 and Z[idx] == 0 and D[idx] == 0 and sm == 1) or
                           (h == 1 and Z[idx] == 1 and D[idx] == 0 and sf == 1)) else 0
            bit = ta ^ (1 if rng.random() < flip else 0)
        calls.append([idx, bit, flip, sw])
    return [sample, junk, calls]


def generate_family(rng, cfg, fam_idx):
    """Generate one synthetic family (4 waves) strictly obeying CONTRACT.md."""
    if rng.random() < cfg.get('p_long_block', 0.0):
        n = rng.randint(cfg['n_long_min'], cfg['n_long_max'])
    else:
        n = rng.randint(cfg['n_min'], cfg['n_max'])
    chrom = str(rng.randint(1, 22))
    gene = f"G{fam_idx % 97}"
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
        mems = [a, b]
        for k in range(a + 1, b):
            if phase[k] is None and rng.random() < 0.35:
                mems.append(k)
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
        idxs = [a, b] + [k for k in range(a + 1, b) if rng.random() < 0.55]
        idxs = sorted(idxs)[:7]
        a, b = idxs[0], idxs[-1]
        junk = round(rng.uniform(*cfg['frag_junk']), 4)
        is_junk = rng.random() < junk
        copy = rng.randint(0, 1)
        calls = []
        for idx in idxs:
            flip = round(rng.uniform(*cfg['frag_flip']), 4)
            if is_junk:
                bit = rng.randint(0, 1)
            else:
                ta = (1 - Z[idx]) if copy == 0 else Z[idx]
                bit = ta ^ (1 if rng.random() < flip else 0)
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
            w0 = rng.choice([1, 2])
            ws = list(range(w0, 4))
        else:
            w_end = rng.choice([1, 2])
            ws = list(range(0, w_end))
        if not can_add_waves(a, b, ws):
            continue
        inner = [k for k in range(a + 1, b) if rng.random() < cfg['mol_density']]
        idxs = sorted([a, b] + inner)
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
            k = _sample_binom(rng, d, p)
            reads.append([d, k])
            fdraw.append(_sample_binom(rng, 12, p))
        followup_draws.append(fdraw)

        if i in cand_sites:
            af = round(rng.uniform(0.0, 0.006), 5)
            ac = rng.randint(1, 3)
            caf = round(rng.uniform(0.001, 0.02), 4)
            role = rng.random()
            if role < 0.45:
                csq = [dict(gene_id=gene, biotype='protein_coding', consequence=rng.choice(['frameshift', 'stop_gained', 'splice_donor', 'splice_acceptor']))]
            elif role < 0.85:
                csq = [dict(gene_id=gene, biotype='protein_coding', consequence='missense_variant', am_pathogenicity=round(rng.uniform(0.86, 0.99), 3))]
            else:
                csq = [dict(gene_id=gene, biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.45)]
        else:
            af = 0.05
            ac = 20
            caf = 0.08
            csq = [dict(gene_id=gene, biotype='protein_coding', consequence='synonymous_variant', am_pathogenicity=0.1)]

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

    return dict(
        chrom=chrom, gene=gene, affected=affected, sites=sites,
        fragments=fragments, wave_mols=wave_mols, rounds=rounds,
        followup_draws=followup_draws, Z=Z, D=D, sm=sm, sf=sf,
    )


def eval_cohort_raw(families, solver_fn):
    origin_sq, spurious_sq, missed_sq, seg_sq, review_loss = [], [], [], [], []
    n_fam = len(families)
    fam_orders = [[] for _ in range(n_fam)]
    fam_reads = [[[list(x) for x in s['reads']] for s in f['sites']] for f in families]

    for w in range(4):
        for fi, f in enumerate(families):
            if w >= 2 and fam_orders[fi][w - 2]:
                for i, j in fam_orders[fi][w - 2]:
                    for site_idx in (i, j):
                        fd = f['followup_draws'][site_idx]
                        for s_idx in range(3):
                            fam_reads[fi][site_idx][s_idx][0] += 12
                            fam_reads[fi][site_idx][s_idx][1] += fd[s_idx]

            sites_w = [dict(s, reads=fam_reads[fi][si]) for si, s in enumerate(f['sites'])]
            case_w = dict(
                chrom=f['chrom'], gene=f['gene'], affected=f['affected'],
                sites=sites_w, fragments=f['fragments'], molecules=f['wave_mols'][w],
                orders=[list(o) for o in fam_orders[fi]],
                rounds=f['rounds'][:w + 1],
            )
            marks = [_annotate_round(case_w, r) for r in case_w['rounds']]
            partners = _candidates(case_w)
            events = ref_releases(case_w, marks, partners)
            pairs = sorted({(i, j) for _, i, j in events})
            origin, scores = solver_fn(case_w, pairs)
            orders = ref_dispatch(case_w, marks, events, pairs, scores)
            fam_orders[fi].append(orders)

            Z, D, sm, sf, aff = f['Z'], f['D'], f['sm'], f['sf'], f['affected']
            for i, u in enumerate(origin):
                origin_sq.append((u - Z[i]) ** 2)
            for (i, j), (p, q) in zip(pairs, scores):
                trans = (Z[i] != Z[j])
                if trans:
                    missed_sq.append((1.0 - p) ** 2)
                else:
                    spurious_sq.append(p ** 2)
                both_sib = trans and (D[i] == 0) and (D[j] == 0) and (sm == 1) and (sf == 1)
                J = (1 if both_sib else 0) if aff else (1 if (trans and not both_sib) else 0)
                seg_sq.append((q - J) ** 2)
                acc = (q >= 0.60)
                review_loss.append(3.0 if (acc and J == 0) else (2.0 if ((not acc) and J == 1) else 0.0))

    return origin_sq, spurious_sq, missed_sq, seg_sq, review_loss


def summarize_raw(raw):
    o, sp, mi, se, re = raw
    return dict(
        origin=float(np.mean(o)), spurious=float(np.mean(sp)),
        missed=float(np.mean(mi)), segregation=float(np.mean(se)),
        review=float(np.mean(re)),
    )


# Strong baselines
def baseline_no_molecules(case, pairs):
    return exact_dp_estimate(dict(case, molecules=[]), pairs)

def baseline_p_molecules_only(case, pairs):
    return exact_dp_estimate(dict(case, molecules=[m for m in case['molecules'] if m[0] == 'P']), pairs)

def baseline_rigid_molecules(case, pairs):
    mols = [[s, j, [[i, b, fl, 0.0 if ci == 0 else 0.001] for ci, (i, b, fl, sw) in enumerate(cs)]] for s, j, cs in case['molecules']]
    return exact_dp_estimate(dict(case, molecules=mols), pairs)

def baseline_no_junk(case, pairs):
    frags = [[0.0005, cs] for _, cs in case['fragments']]
    mols = [[s, 0.0005, cs] for s, _, cs in case['molecules']]
    return exact_dp_estimate(dict(case, fragments=frags, molecules=mols), pairs)

def baseline_no_denovo(case, pairs):
    sites2 = [dict(s, dn=0.0001) for s in case['sites']]
    return exact_dp_estimate(dict(case, sites=sites2), pairs)

def baseline_local_window(case, pairs):
    # Keeps only molecules with span <= 10 (simulating local-window phasing)
    mols = [m for m in case['molecules'] if (m[2][-1][0] - m[2][0][0]) <= 10]
    return exact_dp_estimate(dict(case, molecules=mols), pairs)

def baseline_no_sib_couple(case, pairs):
    sites2 = [dict(s, reads=[list(s['reads'][0]), list(s['reads'][1]), [0, 0]]) for s in case['sites']]
    origin, scores = exact_dp_estimate(dict(case, sites=sites2, molecules=[m for m in case['molecules'] if m[0] != 'S']), pairs)
    aff = bool(case['affected'])
    out = []
    for (i, j), (p, _) in zip(pairs, scores):
        def p_sc(s):
            d, k = s['reads'][2]
            if d == 0:
                return 0.5
            b, e = s['bias'], s['error']
            lc = (b ** k) * ((1 - b) ** (d - k))
            lr = (e ** k) * ((1 - e) ** (d - k))
            return lc / (lc + lr)
        pb = p_sc(case['sites'][i]) * p_sc(case['sites'][j]) * (1 - case['sites'][i]['dn']) * (1 - case['sites'][j]['dn'])
        q = min(p, max(0.0, p * pb if aff else p * (1.0 - pb)))
        out.append([p, q])
    return origin, out


# Final locked configs targeting 0.76x-0.83x ceiling (17%-24% headroom) across ALL 25 ceilings!
CONFIGS = {
    'A': dict(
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
        n_min=18, n_max=30, p_long_block=0.10, n_long_min=40, n_long_max=56,
        p_affected=0.26, dn_range=(0.07, 0.19), p_confirmed=0.06,
        n_phase_sets=2, n_frags=4, frag_junk=(0.08, 0.24), frag_flip=(0.015, 0.055),
        n_mols=15, mol_span_min=11, mol_span_max=28, mol_density=0.56,
        mol_sample_weights=(0.24, 0.30, 0.30, 0.16),
        mol_junk=(0.10, 0.30), mol_flip=(0.012, 0.045), mol_switch=(0.12, 0.30),
        p_mol_persist=0.72, p_mol_added=0.18,
        bias_range=(0.39, 0.54), err_range=(0.008, 0.03),
        parent_depths=[0, 0, 0, 0, 1, 3, 5, 8, 10, 12], sib_depths=[0, 0, 0, 0, 1, 3, 5, 8],
        cand_min=4, cand_max=7, slots_choices=[0, 1, 2],
        p_w0_not_green=0.10, p_not_green=0.15, p_upgrade=0.18, p_benign=0.08,
    ),
    'C': dict(
        n_min=18, n_max=30, p_long_block=0.10, n_long_min=40, n_long_max=54,
        p_affected=0.28, dn_range=(0.035, 0.12), p_confirmed=0.06,
        n_phase_sets=2, n_frags=3, frag_junk=(0.04, 0.16), frag_flip=(0.012, 0.045),
        n_mols=14, mol_span_min=11, mol_span_max=26, mol_density=0.55,
        mol_sample_weights=(0.16, 0.26, 0.26, 0.32),
        mol_junk=(0.05, 0.18), mol_flip=(0.012, 0.045), mol_switch=(0.08, 0.22),
        p_mol_persist=0.72, p_mol_added=0.18,
        bias_range=(0.40, 0.54), err_range=(0.007, 0.026),
        parent_depths=[0, 0, 0, 1, 2, 4, 7, 10, 13], sib_depths=[0, 0, 0, 0, 1, 2, 4, 7],
        cand_min=4, cand_max=7, slots_choices=[1, 1, 2],
        p_w0_not_green=0.08, p_not_green=0.12, p_upgrade=0.15, p_benign=0.06,
    ),
    'D': dict(
        n_min=16, n_max=28, p_long_block=0.10, n_long_min=38, n_long_max=52,
        p_affected=0.16, dn_range=(0.035, 0.12), p_confirmed=0.08,
        n_phase_sets=1, n_frags=3, frag_junk=(0.05, 0.18), frag_flip=(0.012, 0.045),
        n_mols=15, mol_span_min=11, mol_span_max=26, mol_density=0.56,
        mol_sample_weights=(0.24, 0.28, 0.28, 0.20),
        mol_junk=(0.08, 0.25), mol_flip=(0.012, 0.045), mol_switch=(0.16, 0.34),
        p_mol_persist=0.66, p_mol_added=0.22,
        bias_range=(0.40, 0.54), err_range=(0.007, 0.026),
        parent_depths=[0, 0, 0, 2, 4, 7, 10, 14], sib_depths=[0, 0, 0, 0, 1, 3, 5, 7],
        cand_min=4, cand_max=7, slots_choices=[1, 2, 2],
        p_w0_not_green=0.15, p_not_green=0.25, p_upgrade=0.25, p_benign=0.10,
    ),
}

if __name__ == '__main__':
    import sys
    n_pilot = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    only_exact = (len(sys.argv) > 2 and sys.argv[2] == 'exact')
    all_fams = {}
    for name in ['A', 'B', 'C', 'D']:
        rng = random.Random(20260500 + ord(name))
        all_fams[name] = [generate_family(rng, CONFIGS[name], idx) for idx in range(n_pilot)]

    runners = [('EXACT_DP', exact_dp_estimate)]
    if not only_exact:
        runners += [
            ('NO_MOLECULES', baseline_no_molecules),
            ('P_MOLS_ONLY', baseline_p_molecules_only),
            ('RIGID_MOLS', baseline_rigid_molecules),
            ('NO_DENOVO', baseline_no_denovo),
            ('LOCAL_WIN10', baseline_local_window),
            ('NO_SIB_COUPLE', baseline_no_sib_couple),
        ]

    for label, fn in runners:
        t1 = time.time()
        print(f"\n=== {label} ===")
        pooled = [[], [], [], [], []]
        n_fail = 0
        for name in ['A', 'B', 'C', 'D']:
            raw = eval_cohort_raw(all_fams[name], fn)
            for k in range(5):
                pooled[k].extend(raw[k])
            res = summarize_raw(raw)
            c = CEILINGS[name]
            line = []
            for k in ['origin', 'spurious', 'missed', 'segregation', 'review']:
                r = res[k] / c[k]
                mark = '*' if r > 1.0 else ' '
                if r > 1.0:
                    n_fail += 1
                line.append(f"{k[:3]}={res[k]:.4f}({r:.2f}x{mark})")
            print(f"  {name}: " + " | ".join(line))
        pres = summarize_raw(pooled)
        pc = CEILINGS['Pooled']
        pline = []
        for k in ['origin', 'spurious', 'missed', 'segregation', 'review']:
            r = pres[k] / pc[k]
            mark = '*' if r > 1.0 else ' '
            if r > 1.0:
                n_fail += 1
            pline.append(f"{k[:3]}={pres[k]:.4f}({r:.2f}x{mark})")
        print(f"  P: " + " | ".join(pline) + f"  [FAILS={n_fail}/25, t={time.time()-t1:.1f}s]")
