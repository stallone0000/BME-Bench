"""Deterministic hidden workload generator for all adversarial verification families.
Uses the clean /opt/reader RelationExtractor and reader.extract to produce edge potentials.
"""
from __future__ import annotations

import copy
import random
import sys
from typing import Any, Dict, List, Tuple

if "/opt/reader" not in sys.path:
    sys.path.insert(0, "/opt/reader")
import utils as clean_utils  # noqa: E402
import reader as clean_reader  # noqa: E402
import relation as clean_relation  # noqa: E402

KINDS = ["Modify", "Gauge", "Located_at", "Suggestive_of"]
NON_GAUGE_KINDS = ["Modify", "Located_at", "Suggestive_of"]
LABELS = ["ANAT", "MEAS", "OBS-DP", "OBS-DA", "OBS-UC"]

MEAS_ROOTS = [
    ["lvedd"],
    ["lvesd"],
    ["ejection", "fraction"],
    ["la", "diameter"],
    ["la", "volume"],
    ["ivc", "size"],
    ["aortic", "root"],
    ["rv", "basal"],
    ["tapse"],
    ["e/e", "ratio"],
    ["peak", "gradient"],
    ["valve", "area"],
]

ORD_ROOTS = [
    (["mitral", "regurgitation"], "OBS-DP"),
    (["tricuspid", "regurgitation"], "OBS-DP"),
    (["aortic", "stenosis"], "OBS-DP"),
    (["pericardial", "effusion"], "OBS-DA"),
    (["apical", "thrombus"], "OBS-DA"),
    (["wall", "hypokinesis"], "OBS-UC"),
    (["left", "ventricle"], "ANAT"),
    (["right", "atrium"], "ANAT"),
    (["aortic", "valve"], "ANAT"),
    (["mitral", "leaflet"], "ANAT"),
    (["diastolic", "dysfunction"], "OBS-DP"),
    (["pulmonary", "hypertension"], "OBS-UC"),
]

# (hyp_words, ref_alt_words, label, kind)
OBS_DP_MODS = [
    (["mild/moderate"], ["mild", "trace"], "OBS-DP", "Modify"),
    (["mild", "central"], ["trace", "central"], "OBS-DP", "Modify"),
    (["moderate", "eccentric"], ["mild", "eccentric"], "OBS-DP", "Modify"),
    (["normal", "range"], ["upper", "normal"], "OBS-DP", "Modify"),
    (["preserved", "systolic"], ["reduced", "systolic"], "OBS-DP", "Modify"),
    (["calcified", "cusps"], ["thickened", "cusps"], "OBS-DP", "Modify"),
    (["hyperdynamic"], ["hypodynamic"], "OBS-DP", "Modify"),
    (["concentric"], ["eccentric"], "OBS-DP", "Modify"),
    (["grade", "one"], ["grade", "two"], "OBS-DP", "Modify"),
    (["posterior", "wall"], ["anterior", "wall"], "OBS-DP", "Located_at"),
]

CB_MODS_ORD = [
    (["no", "definite"], ["no", "obvious"], "OBS-DA", "Modify"),
    (["cannot", "exclude"], ["possible", "subtle"], "OBS-UC", "Suggestive_of"),
    (["borderline", "high"], ["mildly", "high"], "OBS-UC", "Modify"),
    (["absent", "flow"], ["minimal", "flow"], "OBS-DA", "Modify"),
    (["basal", "inferior"], ["mid", "inferior"], "ANAT", "Located_at"),
    (["posterior", "leaflet"], ["anterior", "leaflet"], "ANAT", "Located_at"),
    (["right", "sided"], ["left", "sided"], "ANAT", "Located_at"),
    (["hemodynamically", "mild"], ["hemodynamically", "trace"], "OBS-DP", "Gauge"),
]

CB_MODS_MEAS = [
    (["4.2", "cm"], ["4.4", "cm"], "MEAS", "Gauge"),
    (["55", "pct"], ["52", "pct"], "MEAS", "Gauge"),
    (["1.8", "cm"], ["2.1", "cm"], "MEAS", "Gauge"),
    (["38", "mm"], ["41", "mm"], "MEAS", "Gauge"),
    (["2.4", "cm2"], ["2.0", "cm2"], "MEAS", "Gauge"),
    (["14", "mmhg"], ["18", "mmhg"], "MEAS", "Gauge"),
]

PORTS_POOL = ["site", "severity", "value", "cert", "qual", "timing"]
CONNECTORS = ["and", "with", "showing", "plus", "beside", "near"]


def _expand_tokens(words: List[str]) -> List[str]:
    return clean_utils.tokenize(" ".join(words))


def _count_tokens(words: List[str]) -> int:
    return len(_expand_tokens(words))


def _clamp(val: float, lo: float = -12.0, hi: float = 12.0) -> float:
    return max(lo, min(hi, val))


def _make_sentence(
    rng: random.Random,
    profile: str,
    b_idx: int,
    f_idx: int,
    g_count: int,
    shared_ports: bool = False,
    cb_alt_prob: float = 0.30,
    meas_prob: float = 0.45,
) -> Dict[str, Any]:
    """Generate one CONTRACT-compliant sentence with balanced clinical stochasticity."""
    roots_spec = []
    for r_i in range(2):
        if rng.random() < meas_prob:
            w = list(rng.choice(MEAS_ROOTS))
            if r_i == 1 and rng.random() < 0.10 and roots_spec[0][1] == "MEAS":
                w = list(roots_spec[0][0])
            lbl = "MEAS"
        else:
            w, lbl = rng.choice(ORD_ROOTS)
            w = list(w)
            if r_i == 1 and rng.random() < 0.10 and roots_spec[0][1] != "MEAS":
                w = list(roots_spec[0][0])
                lbl = roots_spec[0][1]
        roots_spec.append((w, lbl))

    hyp_words: List[str] = []
    ref_words: List[str] = []

    def append_slot(h_w: List[str], r_w: List[str]) -> Tuple[int, int]:
        h_toks = _expand_tokens(h_w)
        r_toks = _expand_tokens(r_w)
        assert len(h_toks) == len(r_toks) and len(h_toks) >= 1
        start = _count_tokens(hyp_words)
        hyp_words.extend(h_w)
        ref_words.extend(r_w)
        end = _count_tokens(hyp_words) - 1
        return start, end

    root_spans = []
    for r_i, (rw, rlbl) in enumerate(roots_spec):
        h_rw = [w.upper() if rng.random() < 0.12 else w for w in rw]
        r_rw = list(rw)
        # Rare root lexical difference (~3%)
        if rng.random() < 0.03 and len(_expand_tokens([r_rw[0]])) == 1:
            r_rw[0] = "cardiac" if r_rw[0] != "cardiac" else "ventricular"
        s, e = append_slot(h_rw, r_rw)
        root_spans.append([s, e, rlbl])
        conn = rng.choice(CONNECTORS)
        append_slot([conn], [conn])

    # Assign ports
    if shared_ports:
        active_ports = PORTS_POOL[: max(2, min(3, g_count - 1))]
        ports = [rng.choice(active_ports) for _ in range(g_count)]
        if len(set(ports)) == len(ports) and g_count >= 2:
            ports[1] = ports[0]
    else:
        ports = [PORTS_POOL[g % len(PORTS_POOL)] for g in range(g_count)]
        if g_count >= 3 and rng.random() < 0.40:
            ports[g_count - 1] = ports[0]

    groups_raw: List[List[List[Any]]] = []
    optional: List[bool] = []
    gold: List[List[Any]] = []
    gold_used_ports = set()
    root_is_meas = [root_spans[0][2] == "MEAS", root_spans[1][2] == "MEAS"]

    # Decide which groups are in gold (aim for 1-2 gold dependents total per sentence so facts match ~40-65%!)
    gold_target_count = rng.choice([1, 2, 2]) if g_count >= 2 else 1
    gold_group_indices = set(rng.sample(range(g_count), min(gold_target_count, g_count)))

    for g_i in range(g_count):
        pref_dest = g_i % 2
        other_dest = 1 - pref_dest
        in_gold_cand = (g_i in gold_group_indices) and ((ports[g_i], pref_dest) not in gold_used_ports)

        # Choose lexical template
        use_cb_base = (rng.random() < cb_alt_prob)
        if use_cb_base and root_is_meas[pref_dest] and rng.random() < 0.45:
            h_mod, r_mod, base_lbl, base_kind = rng.choice(CB_MODS_MEAS)
        elif use_cb_base:
            h_mod, r_mod, base_lbl, base_kind = rng.choice(CB_MODS_ORD)
        else:
            h_mod, r_mod, base_lbl, base_kind = rng.choice(OBS_DP_MODS)
        h_mod = list(h_mod)
        r_mod = list(r_mod)

        # Keep hypothesis and reference tokens aligned ~90% of the time so alt 0 genuinely matches gold!
        if rng.random() < 0.90:
            r_mod = list(h_mod)
        else:
            if len(_expand_tokens(h_mod)) != len(_expand_tokens(r_mod)):
                r_mod = list(h_mod)
                if len(_expand_tokens([r_mod[0]])) == 1:
                    r_mod[0] = "altered" if r_mod[0] != "altered" else "stable"

        h_mod_cased = [w.capitalize() if rng.random() < 0.14 else w for w in h_mod]
        slot_start, slot_end = append_slot(h_mod_cased, r_mod)
        if g_i < g_count - 1:
            conn = rng.choice(CONNECTORS)
            append_slot([conn], [conn])

        if in_gold_cand:
            g_lbl = base_lbl
            if g_lbl == "MEAS" and not root_is_meas[pref_dest]:
                g_lbl = "OBS-DP"
            gold.append([slot_start, slot_end, g_lbl, base_kind, pref_dest])
            gold_used_ports.add((ports[g_i], pref_dest))
            is_opt = (rng.random() < 0.35)
        else:
            # Non-gold candidate group: MUST be optional so omission can recover gold cleanly!
            is_opt = True

        n_alts = rng.choice([2, 2, 3]) if profile == "contention" else rng.choice([2, 2, 3])
        if not in_gold_cand:
            n_alts = rng.choice([1, 2]) if profile != "contention" else rng.choice([1, 2, 2])

        g_alts: List[List[Any]] = []
        used_sig = set()
        for a_i in range(n_alts):
            if a_i == 0:
                a_start, a_end = slot_start, slot_end
                a_dest = pref_dest
                a_lbl = base_lbl
                a_kind = base_kind
            else:
                a_start, a_end = slot_start, slot_end
                if slot_end > slot_start and rng.random() < 0.22:
                    if rng.random() < 0.5:
                        a_end = slot_start
                    else:
                        a_start = slot_end
                if shared_ports and a_i == 1:
                    a_dest = other_dest
                else:
                    a_dest = other_dest if rng.random() < 0.45 else pref_dest

                # Decide whether this competing alt triggers a callback C=1
                if rng.random() < cb_alt_prob:
                    cand_lbls = ["ANAT", "OBS-DA", "OBS-UC"]
                    if root_is_meas[a_dest]:
                        cand_lbls.append("MEAS")
                    a_lbl = rng.choice(cand_lbls)
                    a_kind = "Gauge" if rng.random() < 0.35 else rng.choice(KINDS)
                else:
                    # Non-callback competing alternative (OBS-DP + non-Gauge)
                    a_lbl = "OBS-DP"
                    a_kind = rng.choice(NON_GAUGE_KINDS)

            if a_lbl == "MEAS" and not root_is_meas[a_dest]:
                a_lbl = "OBS-DP"

            sig = (a_start, a_end, a_lbl, a_kind, a_dest)
            if sig in used_sig:
                for k_alt in (KINDS if rng.random() < cb_alt_prob else NON_GAUGE_KINDS):
                    sig2 = (a_start, a_end, a_lbl, k_alt, a_dest)
                    if sig2 not in used_sig:
                        a_kind = k_alt
                        sig = sig2
                        break
            if sig in used_sig:
                continue
            used_sig.add(sig)

            # Mode-structured node potentials:
            # Mode 0: gold-aligned (high on gold alt 0, negative on non-gold optional alts)
            # Mode 1: noisy/over-calling (favors competing / callback alts)
            # Mode 2: conservative / mixed (favors omission or alternate attachment)
            if in_gold_cand and a_i == 0:
                if profile == "contention":
                    node = [
                        round(rng.uniform(1.3, 2.6), 4),
                        round(rng.uniform(-0.3, 1.1), 4),
                        round(rng.uniform(0.3, 1.6), 4),
                    ]
                else:
                    node = [
                        round(rng.uniform(0.9, 2.3), 4),
                        round(rng.uniform(-0.4, 0.9), 4),
                        round(rng.uniform(0.0, 1.3), 4),
                    ]
            elif not in_gold_cand:
                if profile == "contention":
                    node = [
                        round(rng.uniform(-2.4, -0.9), 4),
                        round(rng.uniform(-0.7, 0.9), 4),
                        round(rng.uniform(-1.8, 0.2), 4),
                    ]
                else:
                    node = [
                        round(rng.uniform(-2.0, -0.5), 4),
                        round(rng.uniform(-0.4, 1.2), 4),
                        round(rng.uniform(-1.4, 0.4), 4),
                    ]
            else:
                if profile == "contention":
                    node = [
                        round(rng.uniform(-1.6, 0.1), 4),
                        round(rng.uniform(0.1, 1.5), 4),
                        round(rng.uniform(-0.8, 0.9), 4),
                    ]
                else:
                    node = [
                        round(rng.uniform(-1.2, 0.3), 4),
                        round(rng.uniform(0.2, 1.6), 4),
                        round(rng.uniform(-0.5, 1.1), 4),
                    ]
            g_alts.append([a_start, a_end, a_lbl, a_kind, a_dest, node])

        if not g_alts:
            g_alts.append([slot_start, slot_end, "OBS-DP", "Modify", pref_dest, [0.3, 0.0, -0.2]])
        groups_raw.append(g_alts)
        optional.append(is_opt)

    # Guarantee at least one legal choice vector exists
    used_pd = set()
    for g_i in range(g_count):
        if optional[g_i]:
            continue
        ok = False
        for alt in groups_raw[g_i]:
            pd = (ports[g_i], alt[4])
            if pd not in used_pd:
                used_pd.add(pd)
                ok = True
                break
        if not ok:
            optional[g_i] = True

    hyp_words[-1] = hyp_words[-1] + "."
    ref_words[-1] = ref_words[-1] + "."
    hyp_text = " ".join(hyp_words)
    ref_text = " ".join(ref_words)
    assert len(clean_utils.tokenize(hyp_text)) == len(clean_utils.tokenize(ref_text)) <= 48

    num_spans = 2 + sum(len(g) for g in groups_raw)
    features = [
        [[round(rng.uniform(-1.1, 1.1), 4) for _ in range(4)] for _ in range(num_spans)]
        for _ in range(3)
    ]
    mentions = [
        [[round(rng.uniform(-0.4, 0.4), 4)] for _ in range(num_spans)]
        for _ in range(3)
    ]
    for m_idx in range(3):
        bias = [0.15, -0.10, 0.05][m_idx]
        for s_idx in range(2, num_spans):
            mentions[m_idx][s_idx][0] = round(_clamp(mentions[m_idx][s_idx][0] + bias, -0.7, 0.7), 4)

    return {
        "text": hyp_text,
        "reference": ref_text,
        "roots": root_spans,
        "gold": gold,
        "groups": groups_raw,
        "optional": optional,
        "ports": ports,
        "features": features,
        "mentions": mentions,
    }


def _rand_vec(rng: random.Random, lo: float, hi: float) -> List[float]:
    return [round(rng.uniform(lo, hi), 4) for _ in range(3)]


def _rand_mat(rng: random.Random, diag_lo: float, diag_hi: float, off_lo: float, off_hi: float) -> List[List[float]]:
    return [
        [round(rng.uniform(diag_lo, diag_hi) if i == j else rng.uniform(off_lo, off_hi), 4) for j in range(3)]
        for i in range(3)
    ]


def generate_scored_stream(
    seed: int,
    profile: str,
    model: clean_relation.RelationExtractor,
) -> List[Dict[str, Any]]:
    """Generate one 4-batch x 5-field scored stream for the given profile."""
    rng = random.Random(seed)
    batches: List[Dict[str, Any]] = []

    if profile == "pressure":
        quota_seq = [rng.randint(3, 8) for _ in range(4)]
    elif profile == "cascade":
        quota_seq = [rng.randint(3, 7) for _ in range(4)]
    elif profile == "contention":
        quota_seq = [rng.randint(1, 3) for _ in range(4)]
    elif profile == "drift":
        patterns = [
            [rng.randint(1, 3), rng.randint(5, 9), rng.randint(2, 4), rng.randint(7, 12)],
            [rng.randint(6, 10), rng.randint(1, 3), rng.randint(7, 11), rng.randint(2, 5)],
            [rng.randint(2, 4), rng.randint(1, 2), rng.randint(7, 11), rng.randint(3, 6)],
        ]
        quota_seq = rng.choice(patterns)
    else:
        raise ValueError(f"Unknown profile {profile}")

    for b_idx in range(4):
        N = 5
        sentences = []
        for f_idx in range(N):
            if profile == "pressure":
                g_count = rng.choice([3, 3, 4])
                s = _make_sentence(
                    rng, profile, b_idx, f_idx, g_count,
                    shared_ports=(rng.random() < 0.30),
                    cb_alt_prob=0.22,
                    meas_prob=0.55,
                )
            elif profile == "cascade":
                g_count = rng.choice([3, 3, 4])
                s = _make_sentence(
                    rng, profile, b_idx, f_idx, g_count,
                    shared_ports=(rng.random() < 0.25),
                    cb_alt_prob=0.55,
                    meas_prob=0.28,
                )
            elif profile == "contention":
                g_count = rng.choice([3, 4, 4, 5])
                s = _make_sentence(
                    rng, profile, b_idx, f_idx, g_count,
                    shared_ports=True,
                    cb_alt_prob=0.10,
                    meas_prob=0.30,
                )
            else:  # drift
                g_count = rng.choice([3, 4, 4])
                s = _make_sentence(
                    rng, profile, b_idx, f_idx, g_count,
                    shared_ports=(rng.random() < 0.35),
                    cb_alt_prob=0.30,
                    meas_prob=0.50,
                )
            sentences.append(s)

        if profile == "pressure":
            service = [rng.choice([0, 1, 1, 2, 2]) for _ in range(N)]
            initial = _rand_vec(rng, -0.8, 0.8)
            pressure = [round(rng.uniform(-2.6, -0.8), 4), round(rng.uniform(0.8, 2.6), 4), round(rng.uniform(-1.0, 1.4), 4)]
            escalation = [round(rng.uniform(-2.4, -0.4), 4), round(rng.uniform(0.5, 2.5), 4), round(rng.uniform(-1.2, 1.5), 4)]
            recheck = _rand_vec(rng, -1.2, 1.2)
            excess = _rand_vec(rng, -1.6, 1.6)
            penalty = [round(rng.uniform(0.0, 1.8), 4) for _ in range(3)]
            bridge = _rand_mat(rng, 0.4, 1.6, -0.9, 0.6)
            links = [_rand_mat(rng, 0.3, 1.4, -0.8, 0.6) for _ in range(N - 1)]
        elif profile == "cascade":
            service = [rng.choice([0, 1, 1, 2, 2]) for _ in range(N)]
            initial = _rand_vec(rng, -0.7, 0.7)
            pressure = _rand_vec(rng, -1.5, 1.5)
            escalation = _rand_vec(rng, -1.6, 1.6)
            recheck = [round(rng.uniform(-2.4, -0.6), 4), round(rng.uniform(0.6, 2.5), 4), round(rng.uniform(-1.2, 1.4), 4)]
            excess = _rand_vec(rng, -1.5, 1.5)
            penalty = [round(rng.uniform(0.8, 3.8), 4) for _ in range(3)]
            bridge = _rand_mat(rng, 0.3, 1.5, -0.9, 0.7)
            links = [_rand_mat(rng, 0.2, 1.3, -0.9, 0.7) for _ in range(N - 1)]
        elif profile == "contention":
            service = [rng.choice([3, 3, 4, 4]) for _ in range(N)]
            initial = _rand_vec(rng, -0.9, 0.9)
            pressure = _rand_vec(rng, -0.8, 0.8)
            escalation = _rand_vec(rng, -0.8, 0.8)
            recheck = _rand_vec(rng, -0.7, 0.7)
            excess = _rand_vec(rng, -0.9, 0.9)
            penalty = [round(rng.uniform(0.0, 1.2), 4) for _ in range(3)]
            bridge = _rand_mat(rng, 0.5, 1.7, -0.8, 0.5)
            links = [_rand_mat(rng, 0.5, 1.6, -0.8, 0.5) for _ in range(N - 1)]
        else:  # drift
            service = [rng.choice([0, 1, 1, 2, 2, 3]) for _ in range(N)]
            shift = (-1.0) ** b_idx
            initial = [
                round(rng.uniform(-0.7, 0.7) + 0.8 * shift, 4),
                round(rng.uniform(-0.7, 0.7) - 0.7 * shift, 4),
                round(rng.uniform(-0.7, 0.7), 4),
            ]
            pressure = _rand_vec(rng, -1.8, 1.8)
            escalation = _rand_vec(rng, -1.8, 1.8)
            recheck = _rand_vec(rng, -1.6, 1.6)
            excess = [round(rng.uniform(-2.8, -0.8), 4), round(rng.uniform(0.8, 2.8), 4), round(rng.uniform(-1.5, 1.5), 4)]
            penalty = [round(rng.uniform(0.2, 2.6), 4) for _ in range(3)]
            bridge = _rand_mat(rng, -0.4, 0.8, -1.2, 1.8)
            links = [_rand_mat(rng, 0.1, 1.3, -1.0, 0.9) for _ in range(N - 1)]

        case = {
            "sentences": sentences,
            "initial": initial,
            "pressure": pressure,
            "escalation": escalation,
            "recheck": recheck,
            "excess": excess,
            "penalty": penalty,
            "bridge": bridge,
            "links": links,
            "service": service,
            "quota": int(quota_seq[b_idx]),
            "profile": profile,
        }
        clean_reader.extract(case, model)
        for s in case["sentences"]:
            for g in s["groups"]:
                for alt in g:
                    alt[6] = [round(_clamp(float(v), -12.0, 12.0), 8) for v in alt[6]]
        batches.append(case)

    return batches


def generate_all_scored_streams(
    model: clean_relation.RelationExtractor,
    base_seed: int = 20261230,
) -> Dict[str, List[List[Dict[str, Any]]]]:
    counts = {
        "pressure": 80,
        "cascade": 80,
        "contention": 144,
        "drift": 80,
    }
    streams: Dict[str, List[List[Dict[str, Any]]]] = {}
    offset = 0
    for profile in ("pressure", "cascade", "contention", "drift"):
        n = counts[profile]
        p_streams = []
        for idx in range(n):
            p_streams.append(generate_scored_stream(base_seed + offset * 7919 + idx * 101, profile, model))
        streams[profile] = p_streams
        offset += 1
    return streams


def generate_standalone_audit_cases() -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """20 adversarial standalone annotation pairs testing every audit rule in CONTRACT.md."""
    cases: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []

    def ent(tok, lbl, s, e, rels=None):
        return {
            "tokens": tok,
            "label": lbl,
            "start_ix": s,
            "end_ix": e,
            "relations": list(rels) if rels else [],
        }

    cases.append(("both_empty", {"entities": {}}, {"entities": {}}))
    cases.append((
        "hyp_empty",
        {"entities": {}},
        {"entities": {"r1": ent("lvedd", "MEAS", 0, 0), "r2": ent("effusion", "OBS-DA", 2, 2)}},
    ))
    cases.append((
        "ref_empty",
        {"entities": {"x": ent("aortic valve", "ANAT", 0, 1)}},
        {"entities": {}},
    ))
    cases.append((
        "arbitrary_ids_and_case",
        {"entities": {
            "dep-z": ent("Left Atrium", "ANAT", 4, 5, [["Located_at", "root:alpha"]]),
            "root:alpha": ent("Dilation", "OBS-DP", 7, 7),
        }},
        {"entities": {
            "999": ent("dilation", "OBS-DP", 0, 0),
            "abc": ent("left atrium", "ANAT", 1, 2, [["Located_at", "999"]]),
        }},
    ))
    cases.append((
        "standalone_meas_dep_on_ord_root_match",
        {"entities": {
            "rA": ent("left ventricle", "ANAT", 0, 1),
            "dA": ent("5.4 cm", "MEAS", 3, 4, [["Gauge", "rA"]]),
        }},
        {"entities": {
            "1": ent("Left Ventricle", "ANAT", 10, 11),
            "2": ent("5.4 CM", "MEAS", 12, 13, [["Gauge", "1"]]),
        }},
    ))
    cases.append((
        "standalone_meas_literal_unit_mismatch",
        {"entities": {
            "rA": ent("left ventricle", "ANAT", 0, 1),
            "dA": ent("5.4 cm", "MEAS", 3, 4, [["Gauge", "rA"]]),
        }},
        {"entities": {
            "1": ent("left ventricle", "ANAT", 0, 1),
            "2": ent("54 mm", "MEAS", 3, 4, [["Gauge", "1"]]),
        }},
    ))
    cases.append((
        "literal_number_mismatch",
        {"entities": {
            "r1": ent("lvedd", "MEAS", 0, 0),
            "d1": ent("4.2 cm", "MEAS", 1, 2, [["Gauge", "r1"]]),
        }},
        {"entities": {
            "r1": ent("lvedd", "MEAS", 0, 0),
            "d1": ent("4.20 cm", "MEAS", 1, 2, [["Gauge", "r1"]]),
        }},
    ))
    cases.append((
        "repeated_fact_multiplicity_2_vs_1",
        {"entities": {
            "r1": ent("valve", "ANAT", 0, 0),
            "d1": ent("mild", "OBS-DP", 1, 1, [["Modify", "r1"]]),
            "r2": ent("VALVE", "ANAT", 5, 5),
            "d2": ent("MILD", "OBS-DP", 6, 6, [["Modify", "r2"]]),
        }},
        {"entities": {
            "x": ent("valve", "ANAT", 0, 0),
            "y": ent("mild", "OBS-DP", 1, 1, [["Modify", "x"]]),
        }},
    ))
    cases.append((
        "repeated_meas_fact_2_vs_2",
        {"entities": {
            "a": ent("ef", "MEAS", 0, 0),
            "b": ent("EF", "MEAS", 3, 3),
        }},
        {"entities": {
            "1": ent("ef", "MEAS", 2, 2),
            "2": ent("ef", "MEAS", 6, 6),
        }},
    ))
    cases.append((
        "repeated_meas_fact_1_vs_2",
        {"entities": {"a": ent("ef", "MEAS", 0, 0)}},
        {"entities": {"1": ent("ef", "MEAS", 0, 0), "2": ent("ef", "MEAS", 4, 4)}},
    ))
    cases.append((
        "dependent_multiset_multiplicity",
        {"entities": {
            "r": ent("regurgitation", "OBS-DP", 0, 0),
            "d1": ent("mild", "OBS-DP", 1, 1, [["Modify", "r"]]),
            "d2": ent("MILD", "OBS-DP", 2, 2, [["Modify", "r"]]),
        }},
        {"entities": {
            "r": ent("regurgitation", "OBS-DP", 0, 0),
            "d1": ent("mild", "OBS-DP", 1, 1, [["Modify", "r"]]),
        }},
    ))
    cases.append((
        "no_partial_credit_extra_dep",
        {"entities": {
            "r": ent("mitral regurgitation", "OBS-DP", 0, 1),
            "d1": ent("mild", "OBS-DP", 2, 2, [["Modify", "r"]]),
            "d2": ent("central", "OBS-DP", 3, 3, [["Modify", "r"]]),
            "d3": ent("posterior", "ANAT", 4, 4, [["Located_at", "r"]]),
        }},
        {"entities": {
            "r": ent("mitral regurgitation", "OBS-DP", 0, 1),
            "d1": ent("mild", "OBS-DP", 2, 2, [["Modify", "r"]]),
            "d2": ent("central", "OBS-DP", 3, 3, [["Modify", "r"]]),
        }},
    ))
    cases.append((
        "edge_kind_mismatch",
        {"entities": {
            "r": ent("ef", "MEAS", 0, 0),
            "d": ent("normal", "OBS-DP", 1, 1, [["Modify", "r"]]),
        }},
        {"entities": {
            "r": ent("ef", "MEAS", 0, 0),
            "d": ent("normal", "OBS-DP", 1, 1, [["Gauge", "r"]]),
        }},
    ))
    cases.append((
        "dep_label_mismatch",
        {"entities": {
            "r": ent("effusion", "OBS-DP", 0, 0),
            "d": ent("small", "OBS-DP", 1, 1, [["Modify", "r"]]),
        }},
        {"entities": {
            "r": ent("effusion", "OBS-DP", 0, 0),
            "d": ent("small", "OBS-UC", 1, 1, [["Modify", "r"]]),
        }},
    ))
    cases.append((
        "root_label_mismatch",
        {"entities": {"r": ent("thrombus", "OBS-DA", 0, 0)}},
        {"entities": {"r": ent("thrombus", "OBS-DP", 0, 0)}},
    ))
    cases.append((
        "unequal_masses_reordered_roots",
        {"entities": {
            "u1": ent("stenosis", "OBS-DP", 0, 0),
            "u2": ent("tapse", "MEAS", 2, 2),
            "d_u2": ent("2.1 cm", "MEAS", 3, 4, [["Gauge", "u2"]]),
            "u3": ent("valve", "ANAT", 6, 6),
        }},
        {"entities": {
            "v1": ent("tapse", "MEAS", 0, 0),
            "d_v1": ent("2.1 cm", "MEAS", 1, 2, [["Gauge", "v1"]]),
            "v2": ent("valve", "ANAT", 4, 4),
        }},
    ))
    cases.append((
        "unordered_dependents_match",
        {"entities": {
            "root": ent("wall motion", "OBS-DP", 0, 1),
            "dep_a": ent("basal", "ANAT", 2, 2, [["Located_at", "root"]]),
            "dep_b": ent("mild", "OBS-DP", 3, 3, [["Modify", "root"]]),
            "dep_c": ent("possible", "OBS-UC", 4, 4, [["Suggestive_of", "root"]]),
        }},
        {"entities": {
            "dep_3": ent("possible", "OBS-UC", 9, 9, [["Suggestive_of", "R0"]]),
            "dep_2": ent("mild", "OBS-DP", 8, 8, [["Modify", "R0"]]),
            "R0": ent("Wall Motion", "OBS-DP", 5, 6),
            "dep_1": ent("BASAL", "ANAT", 7, 7, [["Located_at", "R0"]]),
        }},
    ))
    cases.append((
        "no_abbreviation_expansion",
        {"entities": {"r": ent("LV", "ANAT", 0, 0)}},
        {"entities": {"r": ent("left ventricle", "ANAT", 0, 1)}},
    ))
    cases.append((
        "root_bare_vs_attached",
        {"entities": {"r": ent("lvedd", "MEAS", 0, 0)}},
        {"entities": {
            "r": ent("lvedd", "MEAS", 0, 0),
            "d": ent("normal", "OBS-DP", 1, 1, [["Modify", "r"]]),
        }},
    ))
    cases.append((
        "swapped_root_attachments",
        {"entities": {
            "r1": ent("mitral valve", "ANAT", 0, 1),
            "r2": ent("aortic valve", "ANAT", 3, 4),
            "d1": ent("thickened", "OBS-DP", 2, 2, [["Modify", "r1"]]),
            "d2": ent("calcified", "OBS-DP", 5, 5, [["Modify", "r2"]]),
        }},
        {"entities": {
            "r1": ent("mitral valve", "ANAT", 0, 1),
            "r2": ent("aortic valve", "ANAT", 3, 4),
            "d1": ent("thickened", "OBS-DP", 2, 2, [["Modify", "r2"]]),
            "d2": ent("calcified", "OBS-DP", 5, 5, [["Modify", "r1"]]),
        }},
    ))

    return cases


def generate_interface_boundary_fixtures(
    model: clean_relation.RelationExtractor,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Generate adversarial boundary & interface streams (no statistical ceilings)."""
    fixtures: List[Tuple[str, List[Dict[str, Any]]]] = []

    s_min = {
        "text": "left atrium normal and right atrium.",
        "reference": "left atrium normal and right atrium.",
        "roots": [[0, 1, "ANAT"], [4, 5, "ANAT"]],
        "gold": [[2, 2, "OBS-DP", "Modify", 0]],
        "groups": [[[2, 2, "OBS-DP", "Modify", 0, [0.5, -0.2, 0.1]]]],
        "optional": [False],
        "ports": ["qual"],
        "features": [[[0.1, -0.2, 0.3, 0.4], [0.2, 0.1, -0.1, 0.3], [0.5, 0.2, 0.1, -0.2]] for _ in range(3)],
        "mentions": [[[0.1], [0.2], [-0.1]] for _ in range(3)],
    }
    b_min = {
        "sentences": [copy.deepcopy(s_min), copy.deepcopy(s_min)],
        "initial": [0.0, 0.0, 0.0],
        "pressure": [0.0, 0.0, 0.0],
        "escalation": [0.0, 0.0, 0.0],
        "recheck": [0.0, 0.0, 0.0],
        "excess": [0.0, 0.0, 0.0],
        "penalty": [0.0, 0.0, 0.0],
        "bridge": [[0.0] * 3 for _ in range(3)],
        "links": [[[0.0] * 3 for _ in range(3)]],
        "service": [0, 4],
        "quota": 1,
    }
    clean_reader.extract(b_min, model)
    fixtures.append(("minimal_n2_g1_no_profile", [b_min]))

    rng = random.Random(90001)
    extreme_batches = []
    for b_idx, (N, q_val, srv) in enumerate([(3, 12, [0, 0, 0]), (4, 1, [4, 0, 4, 0]), (2, 12, [0, 4])]):
        sents = []
        for f_idx in range(N):
            s = _make_sentence(rng, "cascade", b_idx, f_idx, g_count=3, shared_ports=True, cb_alt_prob=0.55)
            for g in s["groups"]:
                for alt in g:
                    alt[5] = [round(rng.choice([-11.5, -6.0, 0.0, 6.0, 11.5]), 4) for _ in range(3)]
            sents.append(s)
        batch = {
            "sentences": sents,
            "initial": [-12.0, 0.0, 12.0],
            "pressure": [12.0, -12.0, 0.0],
            "escalation": [-12.0, 12.0, 6.0],
            "recheck": [12.0, -12.0, 12.0],
            "excess": [-12.0, 12.0, -6.0],
            "penalty": [12.0, 0.0, 12.0],
            "bridge": [[12.0, -12.0, 0.0], [-12.0, 12.0, 0.0], [0.0, -12.0, 12.0]],
            "links": [[[12.0 if i == j else -12.0 for j in range(3)] for i in range(3)] for _ in range(N - 1)],
            "service": srv,
            "quota": q_val,
        }
        clean_reader.extract(batch, model)
        for s in batch["sentences"]:
            for g in s["groups"]:
                for alt in g:
                    alt[6] = [round(_clamp(float(v), -12.0, 12.0), 8) for v in alt[6]]
        extreme_batches.append(batch)
    fixtures.append(("extreme_potentials_and_quota_jumps", extreme_batches))

    s_tight = {
        "text": "lvedd and lvesd with basal segment and apical view.",
        "reference": "lvedd and lvesd with basal segment and apical view.",
        "roots": [[0, 0, "MEAS"], [2, 2, "MEAS"]],
        "gold": [[4, 5, "ANAT", "Located_at", 1], [7, 8, "ANAT", "Located_at", 0]],
        "groups": [
            [
                [4, 5, "ANAT", "Located_at", 0, [10.0, 10.0, 10.0]],
                [4, 5, "ANAT", "Located_at", 1, [-5.0, -5.0, -5.0]],
            ],
            [
                [7, 8, "ANAT", "Located_at", 0, [0.0, 0.0, 0.0]],
            ],
        ],
        "optional": [False, False],
        "ports": ["site", "site"],
        "features": [[[0.2, 0.1, -0.2, 0.3] for _ in range(5)] for _ in range(3)],
        "mentions": [[[0.1] for _ in range(5)] for _ in range(3)],
    }
    b_tight = {
        "sentences": [copy.deepcopy(s_tight), copy.deepcopy(s_tight)],
        "initial": [0.0, 0.5, -0.5],
        "pressure": [0.5, -0.5, 0.0],
        "escalation": [0.0, 0.5, -0.5],
        "recheck": [1.0, -1.0, 0.0],
        "excess": [0.0, 0.0, 1.0],
        "penalty": [2.0, 1.0, 0.5],
        "bridge": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        "links": [[[0.2, -0.1, 0.0], [-0.1, 0.2, 0.0], [0.0, 0.0, 0.2]]],
        "service": [1, 1],
        "quota": 2,
    }
    clean_reader.extract(b_tight, model)
    fixtures.append(("unique_legal_port_collision", [b_tight]))

    filler_48 = [
        "ef", "and", "ef", "with", "mild/moderate", "55", "pct", "normal",
        "trace/mild", "basal", "apical", "grade", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "twentyone", "twentytwo", "twentythree", "twentyfour",
        "twentyfive", "twentysix", "twentyseven", "twentyeight", "twentynine", "thirty",
        "thirtyone", "thirtytwo", "thirtythree", "thirtyfour.",
    ]
    assert len(clean_utils.tokenize(" ".join(filler_48))) == 48
    s_48 = {
        "text": " ".join(filler_48),
        "reference": " ".join(filler_48),
        "roots": [[0, 0, "MEAS"], [2, 2, "MEAS"]],
        "gold": [[4, 5, "OBS-DP", "Modify", 0], [6, 7, "MEAS", "Gauge", 0]],
        "groups": [
            [
                [4, 5, "OBS-DP", "Modify", 0, [0.5, 0.0, -0.5]],
                [4, 5, "OBS-DP", "Modify", 1, [-0.5, 0.5, 0.5]],
            ],
            [
                [6, 7, "MEAS", "Gauge", 0, [0.4, -0.2, 0.0]],
                [6, 7, "MEAS", "Gauge", 1, [-0.2, 0.8, 0.4]],
            ],
            [
                [9, 10, "OBS-UC", "Modify", 0, [0.0, 0.6, -0.4]],
                [9, 9, "ANAT", "Located_at", 1, [0.2, -0.1, 0.5]],
            ],
        ],
        "optional": [True, False, True],
        "ports": ["sev", "val", "qual"],
        "features": [[[0.1 * ((i + m) % 5 - 2) for _ in range(4)] for i in range(8)] for m in range(3)],
        "mentions": [[[0.05 * (m - 1)] for _ in range(8)] for m in range(3)],
    }
    b_48 = {
        "sentences": [copy.deepcopy(s_48), copy.deepcopy(s_48), copy.deepcopy(s_48)],
        "initial": [0.2, -0.1, 0.0],
        "pressure": [-0.5, 0.8, 0.2],
        "escalation": [0.0, 0.9, -0.4],
        "recheck": [-1.2, 1.4, 0.3],
        "excess": [0.3, -0.7, 0.5],
        "penalty": [3.0, 1.5, 0.5],
        "bridge": [[0.6, -0.2, 0.0], [-0.2, 0.6, 0.0], [0.0, 0.0, 0.6]],
        "links": [
            [[0.5, -0.2, 0.1], [-0.2, 0.5, 0.1], [0.1, -0.1, 0.4]],
            [[0.4, 0.1, -0.2], [0.1, 0.4, -0.2], [-0.2, 0.1, 0.5]],
        ],
        "service": [0, 1, 2],
        "quota": 2,
    }
    clean_reader.extract(b_48, model)
    fixtures.append(("max48_tokens_identical_roots_slot_callback", [b_48, copy.deepcopy(b_48)]))

    rng5 = random.Random(90005)
    b_opt_sents = []
    for f_idx in range(3):
        s = _make_sentence(rng5, "contention", 0, f_idx, g_count=6, shared_ports=True)
        s["optional"] = [True] * 6
        for g in s["groups"]:
            for alt in g:
                alt[5] = [-3.5, -2.5, -4.0]
        b_opt_sents.append(s)
    b_opt = {
        "sentences": b_opt_sents,
        "initial": [0.1, -0.2, 0.3],
        "pressure": [0.0, 0.2, -0.2],
        "escalation": [0.0, 0.0, 0.0],
        "recheck": [0.0, 0.0, 0.0],
        "excess": [0.0, 0.0, 0.0],
        "penalty": [0.5, 0.5, 0.5],
        "bridge": [[0.0] * 3 for _ in range(3)],
        "links": [[[0.0] * 3 for _ in range(3)] for _ in range(2)],
        "service": [2, 2, 2],
        "quota": 4,
    }
    clean_reader.extract(b_opt, model)
    fixtures.append(("g6_all_optional_omissions", [b_opt]))

    return fixtures
