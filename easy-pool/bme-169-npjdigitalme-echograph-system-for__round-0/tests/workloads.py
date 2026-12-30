"""Independent synthetic echocardiography audit workload generator.

Generates:
1. Unit/adversarial audit-reward test cases (exact clinical fact accounting).
2. Structural boundary & hard-constraint decode test cases.
3. 12 distinct adversarial clinical/statistical regimes (12 packets each = 144 packets),
   all strictly conforming to CONTRACT.md and scored via /opt/reader/reader.py +
   /opt/reader/relation.py.
"""

import math
import random
from collections import Counter

KINDS = ["Modify", "Gauge", "Located_at", "Suggestive_of"]
LABELS = ["ANAT", "MEAS", "OBS-DP", "OBS-DA", "OBS-UC"]

# Clinical echocardiography building blocks: each phrase maps cleanly under utils.tokenize
# (no '>', no empty tokens, controlled token counts, realistic echo abbreviations & units).
MEAS_ROOTS = [
    ("LVEF", "LVEF"),
    ("LVEDD", "LVEDD"),
    ("LVESD", "LVESD"),
    ("IVSd", "IVSd"),
    ("LVPWd", "LVPWd"),
    ("RVSP", "RVSP"),
    ("TAPSE", "TAPSE"),
    ("AVA", "AVA"),
    ("LA diameter", "LA diameter"),
    ("aortic root", "aortic root"),
    ("mean gradient", "mean gradient"),
    ("peak velocity", "peak velocity"),
    ("E/A ratio", "E/A ratio"),
    ("E/e ratio", "E/e ratio"),
    ("stroke volume", "stroke volume"),
    ("atrial size", "atrial size"),
]

NON_MEAS_ROOTS = [
    ("regurgitation", "OBS-DP"),
    ("stenosis", "OBS-DP"),
    ("effusion", "OBS-DA"),
    ("hypertrophy", "OBS-DP"),
    ("dilation", "OBS-DP"),
    ("hypokinesis", "OBS-UC"),
    ("thrombus", "OBS-DA"),
    ("calcification", "OBS-DP"),
    ("prolapse", "OBS-UC"),
    ("leaflet", "ANAT"),
    ("ventricle", "ANAT"),
    ("pericardium", "ANAT"),
    ("septum", "ANAT"),
    ("annulus", "ANAT"),
]

# Multi-token phrases (2-3 tokens) allowing overlapping sub-spans within a group.
ANAT_PHRASES = [
    "left ventricular",
    "right ventricular",
    "left atrial",
    "right atrial",
    "mitral valve",
    "aortic valve",
    "tricuspid valve",
    "pulmonic valve",
    "apical septal",
    "basal inferior",
    "mid anterior",
    "ascending aortic",
    "proximal aortic",
    "inferior vena",
]

QUAL_PHRASES = [
    "mildly dilated",
    "moderately reduced",
    "severely thickened",
    "trace central",
    "mild eccentric",
    "moderate focal",
    "preserved systolic",
    "impaired diastolic",
    "normal global",
    "borderline elevated",
    "no significant",
    "possible subtle",
]

MEAS_VALUES = [
    "55%",
    "60%",
    "42%",
    "48 mm",
    "52 mm",
    "11 mm",
    "4.2 cm",
    "3.8 cm",
    "2.6 m/s",
    "1.4 m/s",
    "34 mmHg",
    "18 mmHg",
    "1.2 cm2",
    "28 ml/m2",
    "21 mm",
    "0.9 m/s",
]

MEAS_VALUE_MISMATCHES = [
    ("55%", "55"),
    ("4.2 cm", "4.20 cm"),
    ("48 mm", "4.8 cm"),
    ("2.6 m/s", "2.8 m/s"),
    ("34 mmHg", "32 mmHg"),
    ("11 mm", "12 mm"),
    ("28 ml/m2", "30 ml/m2"),
    ("60%", "58%"),
]

PORTS_POOL = ["value", "site", "severity", "qualifier", "finding", "timing", "region", "grade"]


def _tok_len(phrase, tokenize_fn):
    return len(tokenize_fn(phrase))


def _clamp(v, lo=-11.8, hi=11.8):
    return max(lo, min(hi, float(v)))


def _has_legal_assignment(groups, optional, ports):
    G = len(groups)

    def dfs(g, used):
        if g == G:
            return True
        if optional[g]:
            if dfs(g + 1, used):
                return True
        for alt in groups[g]:
            key = (ports[g], alt[4])
            if key not in used:
                used.add(key)
                if dfs(g + 1, used):
                    return True
                used.remove(key)
        return False

    return dfs(0, set())


def _build_sentence(
    rng,
    tokenize_fn,
    *,
    root_labels,
    n_groups,
    mode_bias,
    style,
    potential_scale=1.0,
    extreme=False,
    duplicate_root_chance=0.0,
    mismatch_prob=0.25,
):
    """Build a single contract-valid sentence with features & mentions for reader.extract."""
    # Construct two root phrases (matching token counts between text and reference).
    r_hyp = []
    r_ref = []
    if duplicate_root_chance > 0.0 and rng.random() < duplicate_root_chance and root_labels[0] == root_labels[1]:
        if root_labels[0] == "MEAS":
            base_h, base_r = rng.choice(MEAS_ROOTS)
        else:
            cands = [p for p, l in NON_MEAS_ROOTS if l == root_labels[0]]
            base_h = base_r = rng.choice(cands)
        # Optionally vary casing between hyp and ref or between the two roots
        r_hyp = [base_h, base_h.lower() if rng.random() < 0.5 else base_h.upper()]
        r_ref = [base_r.lower() if rng.random() < 0.5 else base_r, base_r]
    else:
        used_root_texts = set()
        for rlbl in root_labels:
            for _ in range(20):
                if rlbl == "MEAS":
                    ph, pr = rng.choice(MEAS_ROOTS)
                else:
                    cands = [p for p, l in NON_MEAS_ROOTS if l == rlbl]
                    ph = pr = rng.choice(cands)
                if ph.lower() not in used_root_texts:
                    used_root_texts.add(ph.lower())
                    break
            if rng.random() < 0.25:
                ph = ph.upper() if ph.islower() else ph.lower()
            r_hyp.append(ph)
            r_ref.append(pr)

    # Build token stream: [group slots ...] [root 0] "and" [root 1] [group slots ...] "."
    # Placing groups and roots in distinct segments guarantees disjoint token ranges.
    hyp_words = []
    ref_words = []
    cur_tok = 0

    def append_segment(h_phrase, r_phrase, trailing_dot=False):
        nonlocal cur_tok
        h_seg = h_phrase + ("." if trailing_dot else "")
        r_seg = r_phrase + ("." if trailing_dot else "")
        ht = tokenize_fn(h_seg)
        rt = tokenize_fn(r_seg)
        assert len(ht) == len(rt) and len(ht) > 0, (h_seg, r_seg)
        start = cur_tok
        end = cur_tok + len(ht) - 1
        hyp_words.append(h_seg)
        ref_words.append(r_seg)
        cur_tok += len(ht)
        return start, end

    # Layout: first half of groups, root 0, connector, second half of groups, root 1
    first_half = n_groups // 2
    group_spans = []
    group_meta = []

    def make_group_phrases(g_idx):
        # Pick phrase type compatible with at least one root
        has_meas_root = any(lbl == "MEAS" for lbl in root_labels)
        want_meas_dep = (
            has_meas_root
            and (
                (style in ("meas_heavy", "attachment", "mixed_mass") and g_idx % 2 == 0)
                or (style == "lexical_traps" and rng.random() < 0.5)
                or (rng.random() < 0.30)
            )
        )
        if want_meas_dep:
            if style == "lexical_traps" and rng.random() < 0.6:
                mh, mr = rng.choice(MEAS_VALUE_MISMATCHES)
                # Ensure identical token count
                if _tok_len(mh, tokenize_fn) == _tok_len(mr, tokenize_fn):
                    return mh, mr, "MEAS"
            val = rng.choice(MEAS_VALUES)
            if rng.random() < mismatch_prob:
                # Pick a different value with the SAME token length
                same_len = [v for v in MEAS_VALUES if v != val and _tok_len(v, tokenize_fn) == _tok_len(val, tokenize_fn)]
                ref_val = rng.choice(same_len) if same_len else val
            else:
                ref_val = val
            return val, ref_val, "MEAS"
        else:
            pool = ANAT_PHRASES if (g_idx % 2 == 1 or rng.random() < 0.5) else QUAL_PHRASES
            ph = rng.choice(pool)
            if rng.random() < mismatch_prob:
                same_len = [p for p in pool if p != ph and _tok_len(p, tokenize_fn) == _tok_len(ph, tokenize_fn)]
                pr = rng.choice(same_len) if same_len else ph
            else:
                pr = ph
            if style == "lexical_traps" and rng.random() < 0.4:
                ph = ph.title()
            dep_lbl = "ANAT" if pool is ANAT_PHRASES else rng.choice(["OBS-DP", "OBS-DA", "OBS-UC"])
            return ph, pr, dep_lbl

    group_phrase_specs = [make_group_phrases(g) for g in range(n_groups)]

    for g in range(first_half):
        ph, pr, dlbl = group_phrase_specs[g]
        s_ix, e_ix = append_segment(ph, pr)
        group_spans.append((s_ix, e_ix))
        group_meta.append(dlbl)

    r0_s, r0_e = append_segment(r_hyp[0], r_ref[0])
    append_segment("with", "with")

    for g in range(first_half, n_groups):
        ph, pr, dlbl = group_phrase_specs[g]
        s_ix, e_ix = append_segment(ph, pr)
        group_spans.append((s_ix, e_ix))
        group_meta.append(dlbl)

    r1_s, r1_e = append_segment(r_hyp[1], r_ref[1], trailing_dot=True)

    roots = [[r0_s, r0_e, root_labels[0]], [r1_s, r1_e, root_labels[1]]]
    text = " ".join(hyp_words)
    reference = " ".join(ref_words)

    assert len(tokenize_fn(text)) == len(tokenize_fn(reference)) <= 48

    meas_root_ids = [i for i, lbl in enumerate(root_labels) if lbl == "MEAS"]
    all_root_ids = [0, 1]

    # Assign ports and optionality based on regime style
    ports = []
    optional = []
    if style == "port_exclusion" and n_groups >= 3:
        # Deliberately share ports across multiple groups to create exclusion constraints
        shared_port = "value" if meas_root_ids else "site"
        shared_port2 = "qualifier"
        for g in range(n_groups):
            if g in (0, 1):
                ports.append(shared_port)
                optional.append(g == 1 or rng.random() < 0.5)
            elif g in (2, 3) and n_groups >= 4:
                ports.append(shared_port2)
                optional.append(True)
            else:
                ports.append(PORTS_POOL[(g + 2) % len(PORTS_POOL)])
                optional.append(rng.random() < 0.45)
    else:
        for g in range(n_groups):
            if g < 2 and style == "attachment" and rng.random() < 0.45:
                ports.append("shared_role")
                optional.append(g == 1)
            else:
                ports.append(f"{PORTS_POOL[g % len(PORTS_POOL)]}_{g}")
                opt_p = 0.50 if style in ("short_dense", "extreme") else 0.35
                optional.append(rng.random() < opt_p)

    # Build candidate alternatives per group and gold dependents
    groups = []
    gold = []
    gold_used_ports = set()

    for g in range(n_groups):
        s_ix, e_ix = group_spans[g]
        base_lbl = group_meta[g]
        valid_dests = meas_root_ids if base_lbl == "MEAS" else all_root_ids
        assert valid_dests

        # Determine number of alternatives (1..3)
        if style == "boundary":
            n_alts = 2 if (e_ix > s_ix and rng.random() < 0.75) else rng.choice([1, 2])
        elif style == "assertion":
            n_alts = 2 if base_lbl != "MEAS" else rng.choice([1, 2])
        elif style == "attachment":
            n_alts = 2 if len(valid_dests) == 2 else rng.choice([1, 2])
            if rng.random() < 0.25:
                n_alts = 3
        elif style == "port_exclusion":
            n_alts = 2 if len(valid_dests) == 2 else rng.choice([1, 2])
        elif style in ("short_dense", "long_drift"):
            n_alts = rng.choices([1, 2, 3], weights=[0.35, 0.50, 0.15])[0]
        else:
            n_alts = rng.choices([1, 2, 3], weights=[0.30, 0.55, 0.15])[0]

        alts_5 = []
        seen_5 = set()

        def try_add(a, b, lbl, kind, dest):
            if lbl == "MEAS" and root_labels[dest] != "MEAS":
                return False
            tup = (a, b, lbl, kind, dest)
            if tup in seen_5:
                return False
            seen_5.add(tup)
            alts_5.append(list(tup))
            return True

        primary_dest = valid_dests[0] if g < first_half else valid_dests[-1]
        primary_kind = "Gauge" if base_lbl == "MEAS" else (
            "Located_at" if base_lbl == "ANAT" else rng.choice(["Modify", "Suggestive_of"])
        )
        try_add(s_ix, e_ix, base_lbl, primary_kind, primary_dest)

        # Add secondary/tertiary alternatives tailored to the regime
        attempts = 0
        while len(alts_5) < n_alts and attempts < 20:
            attempts += 1
            if style == "boundary" and e_ix > s_ix and len(alts_5) == 1:
                # Overlapping sub-span boundary disagreement
                sub_s, sub_e = (s_ix + 1, e_ix) if rng.random() < 0.5 else (s_ix, e_ix - 1)
                try_add(sub_s, sub_e, base_lbl, primary_kind, primary_dest)
            elif style == "assertion" and base_lbl != "MEAS":
                alt_lbl = rng.choice([l for l in ["OBS-DP", "OBS-DA", "OBS-UC"] if l != base_lbl])
                try_add(s_ix, e_ix, alt_lbl, primary_kind, primary_dest)
            elif style == "attachment" and len(valid_dests) == 2 and len(alts_5) == 1:
                other_dest = 1 - primary_dest
                try_add(s_ix, e_ix, base_lbl, primary_kind, other_dest)
            elif style == "port_exclusion" and len(valid_dests) == 2:
                other_dest = 1 - primary_dest
                try_add(s_ix, e_ix, base_lbl, primary_kind, other_dest)
            elif style == "lexical_traps":
                alt_kind = rng.choice([k for k in KINDS if k != primary_kind])
                alt_dest = rng.choice(valid_dests)
                try_add(s_ix, e_ix, base_lbl, alt_kind, alt_dest)
            else:
                # Mixed realistic disagreement: same span + alt kind/dest, or sub-span, or alt assertion
                r = rng.random()
                if r < 0.45 and len(valid_dests) == 2:
                    try_add(s_ix, e_ix, base_lbl, primary_kind, 1 - primary_dest)
                elif r < 0.75:
                    alt_kind = rng.choice([k for k in KINDS if k != primary_kind])
                    try_add(s_ix, e_ix, base_lbl, alt_kind, primary_dest)
                elif e_ix > s_ix and r < 0.90:
                    try_add(s_ix + 1, e_ix, base_lbl, primary_kind, primary_dest)
                elif base_lbl != "MEAS":
                    alt_lbl = rng.choice(["OBS-DP", "OBS-DA", "OBS-UC"])
                    try_add(s_ix, e_ix, alt_lbl, primary_kind, primary_dest)
                else:
                    alt_kind = rng.choice([k for k in KINDS if k != primary_kind])
                    try_add(s_ix, e_ix, base_lbl, alt_kind, rng.choice(valid_dests))

        # Assign gold dependent (usually aligned with one of the alternatives so matched mass varies richly)
        include_in_gold = (not optional[g]) or (rng.random() < 0.72)
        if include_in_gold:
            gold_cand = alts_5[0] if rng.random() < 0.75 else rng.choice(alts_5)
            gk = (ports[g], gold_cand[4])
            if gk not in gold_used_ports:
                gold_used_ports.add(gk)
                gold.append(list(gold_cand))

        # Attach mode-dependent node potentials (length-3 vectors in [-12, 12])
        group_entries = []
        for a_idx, alt in enumerate(alts_5):
            # Make modes genuinely disagree on alternative preferences so HMM coupling matters!
            pref_mode = (g + a_idx) % 3
            node_vec = []
            for m in range(3):
                base = 1.4 if m == pref_mode else -0.6
                if a_idx == 0:
                    base += 0.55
                val = (base + mode_bias[m] * 0.4 + rng.gauss(0.0, 0.75)) * potential_scale
                if extreme:
                    val = val * 2.4 + (3.0 if (m == pref_mode and a_idx == 0) else -2.5)
                node_vec.append(round(_clamp(val, -11.5, 11.5), 6))
            group_entries.append(alt + [node_vec])
        groups.append(group_entries)

    # Ensure at least one legal assignment exists (relax optionality if needed)
    if not _has_legal_assignment(groups, optional, ports):
        optional = [True] * n_groups

    # Generate features (3, 2 + total_alts, 4) and mentions (3, 2 + total_alts, 1)
    # so reader.extract(case, scorer) computes genuine PyTorch relation potentials.
    total_alts = sum(len(grp) for grp in groups)
    n_spans = 2 + total_alts
    feat_scale = 1.8 if extreme else 1.2
    ment_scale = 2.6 if extreme else 0.9

    features = []
    mentions = []
    for m in range(3):
        f_mode = []
        m_mode = []
        # Roots 0 and 1
        for r_idx in range(2):
            f_mode.append([round(rng.gauss(0.3 * (m - 1), feat_scale), 5) for _ in range(4)])
            m_mode.append([round(_clamp(rng.gauss(0.2 * mode_bias[m], ment_scale * 0.6), -3.5, 3.5), 5)])
        # Candidate alternatives in exact group order
        for g_idx, grp in enumerate(groups):
            for a_idx, _alt in enumerate(grp):
                sign = 1.0 if ((g_idx + a_idx) % 3 == m) else -0.7
                f_mode.append([round(rng.gauss(0.5 * sign, feat_scale), 5) for _ in range(4)])
                mv = rng.gauss(0.55 * sign + 0.35 * mode_bias[m], ment_scale)
                m_mode.append([round(_clamp(mv, -3.8, 3.8), 5)])
        features.append(f_mode)
        mentions.append(m_mode)

    return {
        "text": text,
        "reference": reference,
        "roots": roots,
        "gold": gold,
        "groups": groups,
        "optional": optional,
        "ports": ports,
        "features": features,
        "mentions": mentions,
    }


def _make_links(rng, N, kind, scale=1.0):
    """Create N-1 transition matrices of size 3x3 strictly in [-12, 12]."""
    links = []
    for i in range(N - 1):
        mat = []
        for a in range(3):
            row = []
            for b in range(3):
                if kind == "sticky":
                    v = (2.6 if a == b else -1.4) + rng.gauss(0.0, 0.35)
                elif kind == "strong_sticky":
                    v = (3.8 if a == b else -2.2) + rng.gauss(0.0, 0.30)
                elif kind == "oscillating":
                    if a == b:
                        v = -3.0 + rng.gauss(0.0, 0.30)
                    elif b == (a + 1) % 3:
                        v = 2.8 + rng.gauss(0.0, 0.30)
                    else:
                        v = -0.8 + rng.gauss(0.0, 0.30)
                elif kind == "drift":
                    # Non-stationary drift across anatomical sections of the report
                    phase = i / max(1, N - 2)
                    target = 0 if phase < 0.33 else (1 if phase < 0.67 else 2)
                    diag = 2.2 if a == b else -0.9
                    pull = 1.4 if b == target else -0.5
                    v = diag + pull + rng.gauss(0.0, 0.35)
                elif kind == "extreme":
                    v = (7.5 if a == b else -4.5) + rng.gauss(0.0, 1.2)
                else:
                    v = (1.8 if a == b else -0.8) + rng.gauss(0.0, 0.45)
                row.append(round(_clamp(v * scale, -11.5, 11.5), 6))
            mat.append(row)
        links.append(mat)
    return links


REGIME_SPECS = [
    ("R01_boundary_disagreement",     dict(N_range=(5, 8),   G_range=(2, 4), style="boundary",       link_kind="moderate",      root_mode="mixed",    pot_scale=1.05)),
    ("R02_assertion_polarity_shift",  dict(N_range=(6, 10),  G_range=(2, 4), style="assertion",      link_kind="sticky",        root_mode="non_meas", pot_scale=1.05)),
    ("R03_attachment_ambiguity",      dict(N_range=(5, 9),   G_range=(2, 5), style="attachment",     link_kind="moderate",      root_mode="all_meas", pot_scale=1.10)),
    ("R04_port_exclusion_coupling",   dict(N_range=(5, 9),   G_range=(3, 6), style="port_exclusion", link_kind="sticky",        root_mode="mixed",    pot_scale=1.00)),
    ("R05_measurement_heavy_stakes",  dict(N_range=(6, 12),  G_range=(2, 5), style="meas_heavy",     link_kind="sticky",        root_mode="all_meas", pot_scale=1.15)),
    ("R06_mixed_mass_asymmetry",      dict(N_range=(6, 12),  G_range=(3, 5), style="mixed_mass",     link_kind="moderate",      root_mode="one_meas", pot_scale=1.05)),
    ("R07_strong_markov_persistence", dict(N_range=(8, 14),  G_range=(2, 4), style="general",        link_kind="strong_sticky", root_mode="mixed",    pot_scale=1.10)),
    ("R08_oscillating_anticorr",      dict(N_range=(6, 12),  G_range=(2, 4), style="general",        link_kind="oscillating",   root_mode="mixed",    pot_scale=1.10)),
    ("R09_short_packet_granularity",  dict(N_range=(2, 4),   G_range=(3, 6), style="short_dense",    link_kind="sticky",        root_mode="mixed",    pot_scale=1.00)),
    ("R10_long_packet_drift",         dict(N_range=(12, 16), G_range=(2, 5), style="long_drift",     link_kind="drift",         root_mode="mixed",    pot_scale=1.15)),
    ("R11_duplicate_facts_lexical",   dict(N_range=(5, 10),  G_range=(2, 4), style="lexical_traps",  link_kind="moderate",      root_mode="dup_mix",  pot_scale=1.05)),
    ("R12_extreme_potentials_shifts", dict(N_range=(5, 12),  G_range=(2, 6), style="extreme",        link_kind="extreme",       root_mode="mixed",    pot_scale=1.00)),
]


def _pick_root_labels(rng, root_mode):
    non_meas = ["OBS-DP", "OBS-DA", "OBS-UC", "ANAT"]
    if root_mode == "all_meas":
        return ["MEAS", "MEAS"]
    if root_mode == "one_meas":
        return ["MEAS", rng.choice(non_meas)] if rng.random() < 0.5 else [rng.choice(non_meas), "MEAS"]
    if root_mode == "non_meas":
        return [rng.choice(non_meas), rng.choice(non_meas)]
    if root_mode == "dup_mix":
        if rng.random() < 0.55:
            lbl = "MEAS" if rng.random() < 0.5 else rng.choice(non_meas)
            return [lbl, lbl]
        return ["MEAS", rng.choice(non_meas)]
    # mixed
    r = rng.random()
    if r < 0.35:
        return ["MEAS", "MEAS"]
    if r < 0.75:
        return ["MEAS", rng.choice(non_meas)]
    return [rng.choice(non_meas), rng.choice(non_meas)]


def validate_contract_packet(packet, tokenize_fn):
    """Strictly assert every CONTRACT.md input invariant on a generated packet."""
    sents = packet["sentences"]
    N = len(sents)
    assert 2 <= N <= 16
    assert len(packet["initial"]) == 3
    assert all(math.isfinite(x) and -12.0 <= x <= 12.0 for x in packet["initial"])
    assert len(packet["links"]) == N - 1
    for mat in packet["links"]:
        assert len(mat) == 3 and all(len(r) == 3 for r in mat)
        for r in mat:
            assert all(math.isfinite(x) and -12.0 <= x <= 12.0 for x in r)

    for s in sents:
        assert ">" not in s["text"] and ">" not in s["reference"]
        ht = tokenize_fn(s["text"])
        rt = tokenize_fn(s["reference"])
        assert len(ht) == len(rt) and 1 <= len(ht) <= 48
        assert all(len(t) > 0 for t in ht) and all(len(t) > 0 for t in rt)

        roots = s["roots"]
        assert len(roots) == 2
        occupied = set()
        for r_s, r_e, r_lbl in roots:
            assert 0 <= r_s <= r_e < len(ht)
            assert r_lbl in LABELS
            for t in range(r_s, r_e + 1):
                assert t not in occupied
                occupied.add(t)

        for g_s, g_e, g_lbl, g_kind, g_dest in s["gold"]:
            assert 0 <= g_s <= g_e < len(rt)
            assert g_lbl in LABELS and g_kind in KINDS and g_dest in (0, 1)
            if g_lbl == "MEAS":
                assert roots[g_dest][2] == "MEAS"

        groups = s["groups"]
        G = len(groups)
        assert 1 <= G <= 6
        assert len(s["optional"]) == G and len(s["ports"]) == G
        for grp in groups:
            assert 1 <= len(grp) <= 3
            grp_tokens = set()
            for alt in grp:
                assert len(alt) == 7
                a_s, a_e, a_lbl, a_kind, a_dest, node, edge = alt
                assert 0 <= a_s <= a_e < len(ht)
                assert a_lbl in LABELS and a_kind in KINDS and a_dest in (0, 1)
                if a_lbl == "MEAS":
                    assert roots[a_dest][2] == "MEAS"
                assert len(node) == 3 and len(edge) == 3
                assert all(math.isfinite(x) and -12.0 <= x <= 12.0 for x in node)
                assert all(math.isfinite(x) and -12.0 <= x <= 12.0 for x in edge)
                for t in range(a_s, a_e + 1):
                    assert t not in occupied
                    grp_tokens.add(t)
            occupied.update(grp_tokens)
        assert _has_legal_assignment(groups, s["optional"], s["ports"])


def generate_regime_packets(extract_fn, scorer, tokenize_fn, packets_per_regime=12, base_seed=20260417):
    """Generate the 12 adversarial regimes (12 packets each) deterministically."""
    regimes = []
    for r_idx, (name, cfg) in enumerate(REGIME_SPECS):
        rng = random.Random(base_seed + r_idx * 10007)
        packets = []
        for p_idx in range(packets_per_regime):
            N = rng.randint(*cfg["N_range"])
            if cfg["style"] == "short_dense" and p_idx < 3:
                N = 2  # Guarantee exact boundary N=2 coverage
            if cfg["style"] == "long_drift" and p_idx < 3:
                N = 16  # Guarantee exact boundary N=16 coverage

            init_scale = 3.5 if cfg["style"] == "extreme" else 0.9
            initial = [round(_clamp(rng.gauss(0.0, init_scale), -11.5, 11.5), 6) for _ in range(3)]
            links = _make_links(rng, N, cfg["link_kind"])

            sentences = []
            for s_idx in range(N):
                G = rng.randint(*cfg["G_range"])
                if cfg["style"] == "port_exclusion" and s_idx % 2 == 0:
                    G = max(4, G)
                if cfg["style"] == "extreme":
                    # Mix sharp/extreme sentences with softer ambiguous ones in the same packet
                    is_ext = (s_idx % 2 == 0)
                else:
                    is_ext = False
                mode_bias = [rng.gauss(0.0, 1.0) for _ in range(3)]
                root_labels = _pick_root_labels(rng, cfg["root_mode"])
                dup_chance = 0.65 if cfg["style"] == "lexical_traps" else 0.0
                sent = _build_sentence(
                    rng,
                    tokenize_fn,
                    root_labels=root_labels,
                    n_groups=G,
                    mode_bias=mode_bias,
                    style=cfg["style"],
                    potential_scale=cfg["pot_scale"],
                    extreme=is_ext,
                    duplicate_root_chance=dup_chance,
                )
                sentences.append(sent)

            case = {"sentences": sentences, "initial": initial, "links": links}
            # Run genuine upstream PyTorch relation scoring head via /opt/reader/reader.py
            case = extract_fn(case, scorer)
            # Clamp edge potentials strictly inside [-12, 12] if extreme mentions pushed slightly over
            for s in case["sentences"]:
                for grp in s["groups"]:
                    for alt in grp:
                        alt[6] = [round(_clamp(v, -11.95, 11.95), 8) for v in alt[6]]
            validate_contract_packet(case, tokenize_fn)
            packets.append(case)
        regimes.append((name, packets))
    return regimes


def generate_boundary_decode_cases(extract_fn, scorer, tokenize_fn):
    """Targeted structural boundary & hard-constraint test cases."""
    cases = []

    # 1. Minimal N=2, G=1, 1 alternative, deterministic
    s_min = {
        "text": "mild mitral regurgitation and normal pericardium.",
        "reference": "mild mitral regurgitation and normal pericardium.",
        "roots": [[2, 2, "OBS-DP"], [5, 5, "ANAT"]],
        "gold": [[0, 1, "ANAT", "Located_at", 0]],
        "groups": [[[0, 1, "ANAT", "Located_at", 0, [1.0, -1.0, 0.5], [0.5, 0.2, -0.3]]]],
        "optional": [False],
        "ports": ["site"],
    }
    cases.append(("min_n2_g1_deterministic", {
        "sentences": [s_min, s_min],
        "initial": [0.0, 0.0, 0.0],
        "links": [[[0.0] * 3 for _ in range(3)]],
    }))

    # 2. Forced bipartite port-exclusion (2 mandatory groups sharing port 'value' on 2 MEAS roots)
    s_bip = {
        "text": "55% LVEF and 48 mm LVEDD.",
        "reference": "55% LVEF and 48 mm LVEDD.",
        "roots": [[1, 1, "MEAS"], [5, 5, "MEAS"]],
        "gold": [[0, 0, "MEAS", "Gauge", 0], [3, 4, "MEAS", "Gauge", 1]],
        "groups": [
            [
                [0, 0, "MEAS", "Gauge", 0, [2.0, -1.0, 0.0], [1.0, -0.5, 0.0]],
                [0, 0, "MEAS", "Gauge", 1, [-1.0, 2.0, 0.0], [-0.5, 1.0, 0.0]],
            ],
            [
                [3, 4, "MEAS", "Gauge", 0, [-1.0, 2.0, 0.0], [-0.5, 1.0, 0.0]],
                [3, 4, "MEAS", "Gauge", 1, [2.0, -1.0, 0.0], [1.0, -0.5, 0.0]],
            ],
        ],
        "optional": [False, False],
        "ports": ["value", "value"],
    }
    cases.append(("bipartite_port_exclusion", {
        "sentences": [s_bip, s_bip, s_bip],
        "initial": [0.2, -0.1, 0.0],
        "links": [
            [[2.5, -1.5, -1.0], [-1.5, 2.5, -1.0], [-1.0, -1.0, 2.0]],
            [[2.5, -1.5, -1.0], [-1.5, 2.5, -1.0], [-1.0, -1.0, 2.0]],
        ],
    }))

    # 3. Cross-kind & cross-entity-type port collision (mandatory vs optional on same port+dest)
    s_cross = {
        "text": "mild central mitral regurgitation and normal septum.",
        "reference": "mild central mitral regurgitation and normal septum.",
        "roots": [[3, 3, "OBS-DP"], [6, 6, "ANAT"]],
        "gold": [[0, 0, "OBS-DP", "Modify", 0]],
        "groups": [
            [[0, 0, "OBS-DP", "Modify", 0, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]],
            [[1, 2, "ANAT", "Located_at", 0, [11.0, 11.0, 11.0], [11.0, 11.0, 11.0]]],  # HUGE weight, MUST be omitted!
            [[5, 5, "OBS-DP", "Modify", 1, [0.2, -0.3, 0.8], [0.1, 0.2, -0.4]]],
        ],
        "optional": [False, True, True],
        "ports": ["roleA", "roleA", "roleB"],
    }
    cases.append(("cross_type_port_collision_forced_omit", {
        "sentences": [s_cross, s_cross],
        "initial": [0.0, 0.0, 0.0],
        "links": [[[0.5, -0.2, 0.0], [-0.2, 0.5, 0.0], [0.0, 0.0, 0.5]]],
    }))

    # 4. Exact boundary potentials at [-12.0, +12.0] (numerical overflow/underflow stress)
    s_ext = {
        "text": "2.6 m/s TR velocity and 34 mmHg RVSP.",
        "reference": "2.6 m/s TR velocity and 34 mmHg RVSP.",
        "roots": [[3, 4, "MEAS"], [8, 8, "MEAS"]],
        "gold": [[0, 2, "MEAS", "Gauge", 0], [6, 7, "MEAS", "Gauge", 1]],
        "groups": [
            [
                [0, 2, "MEAS", "Gauge", 0, [12.0, -12.0, 12.0], [12.0, -12.0, 12.0]],
                [0, 1, "MEAS", "Gauge", 0, [-12.0, 12.0, -12.0], [-12.0, 12.0, -12.0]],
            ],
            [
                [6, 7, "MEAS", "Gauge", 1, [12.0, 11.8, -12.0], [12.0, 11.7, -12.0]],
            ],
        ],
        "optional": [False, True],
        "ports": ["vel", "grad"],
    }
    cases.append(("extreme_bounds_pm12", {
        "sentences": [s_ext, s_ext, s_ext, s_ext],
        "initial": [12.0, 11.5, -12.0],
        "links": [
            [[12.0, -12.0, -12.0], [-12.0, 12.0, -12.0], [-12.0, -12.0, 12.0]]
            for _ in range(3)
        ],
    }))

    # 5. Exact 48-token sentence with slashes and trailing periods, N=16, G=6
    rng = random.Random(99991)
    # Build a 48-token sentence explicitly:
    # 6 groups * 2 tokens (12) + 2 roots * 2 tokens (4) + 32 filler tokens = 48 tokens
    filler = " ".join(["echo"] * 16)
    text_48 = (
        f"left atrial 55% LVEF. {filler} "
        f"mild mitral 2.6 m/s E/A ratio "
        f"normal septal 34 mmHg RVSP. "
        f"{' '.join(['view'] * 14)}."
    )
    toks_48 = tokenize_fn(text_48)
    # Adjust filler to hit exactly 48 tokens
    need = 48 - len(toks_48)
    if need > 0:
        text_48 = text_48[:-1] + " " + " ".join(["note"] * need) + "."
    toks_48 = tokenize_fn(text_48)
    assert len(toks_48) == 48, len(toks_48)
    # Locate exact token spans:
    # 0..1: left atrial, 2: 55%, 3: LVEF, 4..19: echo x16,
    # 20..21: mild mitral, 22..24: 2.6 m s, 25..27: E A ratio,
    # 28..29: normal septal, 30..31: 34 mmHg, 32: RVSP
    s_48 = {
        "text": text_48,
        "reference": text_48,
        "roots": [[3, 3, "MEAS"], [32, 32, "MEAS"]],
        "gold": [
            [0, 1, "ANAT", "Located_at", 0],
            [2, 2, "MEAS", "Gauge", 0],
            [22, 24, "MEAS", "Gauge", 0],
            [30, 31, "MEAS", "Gauge", 1],
        ],
        "groups": [
            [[0, 1, "ANAT", "Located_at", 0, [0.8, -0.4, 0.2], [0.5, -0.2, 0.1]]],
            [[2, 2, "MEAS", "Gauge", 0, [0.5, 0.9, -0.3], [0.3, 0.6, -0.1]],
             [2, 2, "MEAS", "Gauge", 1, [-0.5, 0.2, 0.7], [-0.2, 0.1, 0.4]]],
            [[20, 21, "OBS-DP", "Modify", 0, [-0.2, 0.6, 0.1], [0.1, 0.3, -0.2]]],
            [[22, 24, "MEAS", "Gauge", 0, [0.7, -0.5, 0.4], [0.4, -0.3, 0.2]]],
            [[28, 29, "ANAT", "Located_at", 1, [0.3, 0.1, -0.6], [0.2, 0.0, -0.4]]],
            [[30, 31, "MEAS", "Gauge", 1, [0.9, -0.2, 0.5], [0.6, -0.1, 0.3]]],
        ],
        "optional": [True, False, True, True, True, False],
        "ports": ["p0", "p1", "p2", "p3", "p4", "p5"],
    }
    cases.append(("max_n16_g6_48tok", {
        "sentences": [s_48 for _ in range(16)],
        "initial": [0.3, -0.1, 0.2],
        "links": [[[1.5 if a == b else -0.6 for b in range(3)] for a in range(3)] for _ in range(15)],
    }))

    for _, c in cases:
        validate_contract_packet(c, tokenize_fn)
    return cases


def generate_audit_unit_cases():
    """Adversarial unit tests for rewards.compute_reward(hyp, ref, 'audit')."""
    cases = []

    # 1. Case folding on tokens ONLY, literal units & numbers, exact label/kind sensitivity
    cases.append((
        "case_folding_match",
        {"entities": {
            "1": {"tokens": "LVEF", "label": "MEAS", "start_ix": 2, "end_ix": 2, "relations": []},
            "2": {"tokens": "Left Ventricular", "label": "ANAT", "start_ix": 0, "end_ix": 1, "relations": [["Located_at", "1"]]},
            "3": {"tokens": "55%", "label": "MEAS", "start_ix": 3, "end_ix": 3, "relations": [["Gauge", "1"]]},
        }},
        {"entities": {
            "10": {"tokens": "lvef", "label": "MEAS", "start_ix": 9, "end_ix": 9, "relations": []},
            "11": {"tokens": "55%", "label": "MEAS", "start_ix": 12, "end_ix": 12, "relations": [["Gauge", "10"]]},
            "12": {"tokens": "left ventricular", "label": "ANAT", "start_ix": 7, "end_ix": 8, "relations": [["Located_at", "10"]]},
        }},
        [10, 10, 10],
    ))

    # 2. Literal number/unit preservation: "55%" != "55", "4.2" != "4.20"
    cases.append((
        "literal_unit_no_normalization",
        {"entities": {
            "1": {"tokens": "LVEF", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "2": {"tokens": "55%", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": [["Gauge", "1"]]},
            "3": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 3, "end_ix": 3, "relations": []},
        }},
        {"entities": {
            "1": {"tokens": "LVEF", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "2": {"tokens": "55", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": [["Gauge", "1"]]},
            "3": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 3, "end_ix": 3, "relations": []},
        }},
        [1, 11, 11],
    ))

    # 3. Root with NO dependents included as a fact + no partial credit on other root
    cases.append((
        "bare_root_and_no_partial_credit",
        {"entities": {
            "1": {"tokens": "thrombus", "label": "OBS-DA", "start_ix": 0, "end_ix": 0, "relations": []},
            "2": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": []},
            "3": {"tokens": "mild", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": [["Modify", "2"]]},
        }},
        {"entities": {
            "1": {"tokens": "thrombus", "label": "OBS-DA", "start_ix": 0, "end_ix": 0, "relations": []},
            "2": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": []},
            "3": {"tokens": "mild", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": [["Modify", "2"]]},
            "4": {"tokens": "mitral", "label": "ANAT", "start_ix": 1, "end_ix": 1, "relations": [["Located_at", "2"]]},
        }},
        [1, 2, 2],
    ))

    # 4. Duplicate roots producing identical facts: multiplicity 2 in hyp vs 1 in ref
    cases.append((
        "duplicate_fact_multiplicity_2_vs_1",
        {"entities": {
            "1": {"tokens": "size", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "normal", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
            "3": {"tokens": "Size", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": []},
            "4": {"tokens": "NORMAL", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "3"]]},
        }},
        {"entities": {
            "1": {"tokens": "size", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "normal", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
            "3": {"tokens": "size", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": []},
            "4": {"tokens": "dilated", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "3"]]},
        }},
        [10, 20, 20],
    ))

    # 5. Duplicate roots producing identical facts: multiplicity 2 in both
    cases.append((
        "duplicate_fact_multiplicity_2_vs_2",
        {"entities": {
            "1": {"tokens": "size", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "normal", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
            "3": {"tokens": "size", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": []},
            "4": {"tokens": "normal", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "3"]]},
        }},
        {"entities": {
            "1": {"tokens": "SIZE", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "Normal", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
            "3": {"tokens": "size", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": []},
            "4": {"tokens": "normal", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "3"]]},
        }},
        [20, 20, 20],
    ))

    # 6. Multiset of dependents: duplicate dependent triple on same root (2 vs 1 -> NO match)
    cases.append((
        "dependent_multiset_multiplicity",
        {"entities": {
            "1": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 4, "end_ix": 4, "relations": []},
            "2": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
            "3": {"tokens": "Mild", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": [["Modify", "1"]]},
        }},
        {"entities": {
            "1": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 4, "end_ix": 4, "relations": []},
            "2": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
        }},
        [0, 1, 1],
    ))

    # 7. Root order swapped, IDs arbitrary, label mismatch vs kind mismatch
    cases.append((
        "swapped_roots_and_kind_mismatch",
        {"entities": {
            "7": {"tokens": "RVSP", "label": "MEAS", "start_ix": 5, "end_ix": 5, "relations": []},
            "8": {"tokens": "34 mmHg", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": [["Gauge", "7"]]},
            "3": {"tokens": "stenosis", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": []},
            "4": {"tokens": "aortic", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "3"]]},
        }},
        {"entities": {
            "1": {"tokens": "stenosis", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "aortic", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": [["Located_at", "1"]]},
            "5": {"tokens": "rvsp", "label": "MEAS", "start_ix": 5, "end_ix": 5, "relations": []},
            "6": {"tokens": "34 mmhg", "label": "MEAS", "start_ix": 4, "end_ix": 4, "relations": [["Gauge", "5"]]},
        }},
        [10, 11, 11],
    ))

    # 8. Label sensitivity on assertion status (OBS-DP vs OBS-DA)
    cases.append((
        "assertion_label_sensitivity",
        {"entities": {
            "1": {"tokens": "effusion", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "pericardial", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": [["Located_at", "1"]]},
        }},
        {"entities": {
            "1": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 1, "end_ix": 1, "relations": []},
            "2": {"tokens": "pericardial", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": [["Located_at", "1"]]},
        }},
        [0, 1, 1],
    ))

    return cases
