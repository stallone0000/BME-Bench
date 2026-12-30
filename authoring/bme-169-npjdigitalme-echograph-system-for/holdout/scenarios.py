"""Deterministic independent workload, audit, and boundary scenario generator.

Strictly obeys CONTRACT.md and generates all edge potentials through the clean
upstream RelationExtractor.score() and reader.extract() in /opt/reader/.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import random
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

from engine import (
    VALID_KINDS,
    VALID_LABELS,
    compile_sentence,
    enumerate_legal_choices,
    reference_audit,
    tokenize,
)


def _load_clean_module(name: str, filename: str):
    for root in ("/opt/reader", "/workspace"):
        path = os.path.join(root, filename)
        if os.path.exists(path):
            added = False
            if root not in sys.path:
                sys.path.insert(0, root)
                added = True
            try:
                spec = importlib.util.spec_from_file_location(name, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
            finally:
                if added and sys.path and sys.path[0] == root:
                    sys.path.pop(0)
    raise RuntimeError(f"Could not locate clean {filename}")


_CLEAN_RELATION = _load_clean_module("_clean_relation", "relation.py")
_CLEAN_READER = _load_clean_module("_clean_reader", "reader.py")

# Synthetic echocardiography lexicons (no external data, literal units/laterality)
MEAS_ROOTS = [
    ("LVEF", "58 %", "MEAS"),
    ("LVEDD", "5.2 cm", "MEAS"),
    ("LVESD", "3.4 cm", "MEAS"),
    ("LA", "diameter", "MEAS"),
    ("IVS", "thickness", "MEAS"),
    ("RVSP", "34 mmHg", "MEAS"),
    ("TAPSE", "2.1 cm", "MEAS"),
    ("E/A", "ratio", "MEAS"),
    ("AVA", "1.4 cm2", "MEAS"),
    ("PG", "peak", "MEAS"),
]

ORD_ROOTS = [
    ("mitral", "regurgitation", "OBS-DP"),
    ("tricuspid", "regurgitation", "OBS-DP"),
    ("aortic", "stenosis", "OBS-DP"),
    ("pericardial", "effusion", "OBS-DA"),
    ("wall", "hypokinesis", "OBS-UC"),
    ("atrial", "dilation", "OBS-DP"),
    ("ventricular", "hypertrophy", "OBS-DP"),
    ("leaflet", "thickening", "OBS-UC"),
    ("pulmonary", "hypertension", "OBS-UC"),
    ("diastolic", "dysfunction", "OBS-DP"),
]

MODIFIERS = [
    ("mild", "mild/moderate", "OBS-DP", "Modify", "sev"),
    ("moderate", "severe", "OBS-DP", "Modify", "sev"),
    ("trace", "trivial", "OBS-UC", "Modify", "sev"),
    ("eccentric", "central", "OBS-DP", "Modify", "jet"),
    ("concentric", "asymmetric", "OBS-DP", "Modify", "geom"),
    ("normal", "borderline", "OBS-DP", "Modify", "status"),
    ("no", "absent", "OBS-DA", "Modify", "assert"),
    ("possible", "probable", "OBS-UC", "Suggestive_of", "assert"),
]

ANAT_DEPS = [
    ("left", "right", "ANAT", "Located_at", "lat"),
    ("anterior", "posterior", "ANAT", "Located_at", "wall"),
    ("apical", "basal", "ANAT", "Located_at", "seg"),
    ("interventricular", "interatrial", "ANAT", "Located_at", "site"),
    ("mitral", "aortic", "ANAT", "Located_at", "valve"),
    ("subvalvular", "annular", "ANAT", "Located_at", "zone"),
]

MEAS_DEPS = [
    ("5.4 cm", "54 mm", "MEAS", "Gauge", "val"),
    ("42 mL/m2", "42 ml", "MEAS", "Gauge", "val"),
    ("3.8 m/s", "3.6 m/s", "MEAS", "Gauge", "vel"),
    ("1.2 cm.", "1.2 cm", "MEAS", "Gauge", "size"),
    ("60 %", "55 %", "MEAS", "Gauge", "pct"),
]

CONNECTORS = ["with", "and", "showing", "on", "at", "near", "without", "for"]


def _assert_sentence_contract(sent: dict) -> None:
    assert ">" not in sent["text"] and ">" not in sent["reference"], "Forbidden '>' in text"
    tok_h = tokenize(sent["text"])
    tok_r = tokenize(sent["reference"])
    assert len(tok_h) == len(tok_r), f"Token grid mismatch: {len(tok_h)} vs {len(tok_r)}"
    assert 1 <= len(tok_h) <= 48, f"Token length {len(tok_h)} out of [1, 48]"
    assert all(len(t) > 0 for t in tok_h) and all(len(t) > 0 for t in tok_r), "Empty token"

    roots = sent["roots"]
    assert len(roots) == 2, "Must have exactly 2 roots"
    occupied_roots = set()
    for r in roots:
        s, e, lbl = r
        assert 0 <= s <= e < len(tok_h) and lbl in VALID_LABELS
        for pos in range(s, e + 1):
            assert pos not in occupied_roots
            occupied_roots.add(pos)

    gold_occ = set()
    for g_dep in sent["gold"]:
        s, e, lbl, kind, dest = g_dep
        assert 0 <= s <= e < len(tok_h) and lbl in VALID_LABELS and kind in VALID_KINDS
        assert dest in (0, 1)
        if lbl == "MEAS":
            assert roots[dest][2] == "MEAS", "MEAS gold dependent must attach to MEAS root"
        for pos in range(s, e + 1):
            assert pos not in occupied_roots and pos not in gold_occ
            gold_occ.add(pos)

    groups = sent["groups"]
    G = len(groups)
    assert 1 <= G <= 6
    assert len(sent["optional"]) == G and len(sent["ports"]) == G
    used_group_pos = set()
    for g_idx, grp in enumerate(groups):
        assert 1 <= len(grp) <= 3
        g_pos = set()
        for alt in grp:
            s, e, lbl, kind, dest, node, edge = alt
            assert 0 <= s <= e < len(tok_h) and lbl in VALID_LABELS and kind in VALID_KINDS
            assert dest in (0, 1)
            if lbl == "MEAS":
                assert roots[dest][2] == "MEAS", "MEAS alt dependent must attach to MEAS root"
            assert len(node) == 3 and len(edge) == 3
            for v in node + edge:
                assert math.isfinite(v) and -12.0 <= v <= 12.0, f"Potential out of range: {v}"
            for pos in range(s, e + 1):
                assert pos not in occupied_roots and pos not in used_group_pos
                g_pos.add(pos)
        used_group_pos.update(g_pos)

    assert len(enumerate_legal_choices(sent)) >= 1, "No legal choices exist"


def _build_token_pair(raw_h: str, raw_r: str) -> Tuple[List[str], List[str], str, str]:
    """Ensure hypothesis and reference fragments have identical tokenized lengths."""
    th = tokenize(raw_h)
    tr = tokenize(raw_r)
    if len(th) != len(tr):
        raw_r = raw_h
        tr = list(th)
    return th, tr, raw_h, raw_r


def _make_sentence(
    rng: random.Random,
    ref_model,
    cfg: dict,
    batch_idx: int,
    field_idx: int,
) -> dict:
    """Build one synthetic echo sentence and score its edges via RelationExtractor.score()."""
    # Choose root types: B in {2, 11, 20}
    meas_prob = cfg["meas_root_prob"]
    r_specs = []
    for _ in range(2):
        if rng.random() < meas_prob:
            w1, w2, lbl = rng.choice(MEAS_ROOTS)
        else:
            w1, w2, lbl = rng.choice(ORD_ROOTS)
        r_specs.append((w1, w2, lbl))

    # Optionally make roots identical in port_contention regime (multiplicity test)
    if cfg.get("identical_root_prob", 0.0) > 0 and rng.random() < cfg["identical_root_prob"]:
        r_specs[1] = r_specs[0]

    G = rng.randint(cfg["g_min"], cfg["g_max"])

    # Assemble parallel token streams for text (hyp) and reference (ref)
    h_words: List[str] = []
    r_words: List[str] = []
    cur_pos = 0

    def append_fragment(fh: str, fr: str) -> Tuple[int, int]:
        nonlocal cur_pos
        th, tr, fh, fr = _build_token_pair(fh, fr)
        start = cur_pos
        h_words.append(fh)
        r_words.append(fr)
        cur_pos += len(th)
        return start, cur_pos - 1

    # Add root 0
    r0_h = f"{r_specs[0][0]} {r_specs[0][1]}"
    r0_r = r0_h
    if rng.random() < 0.15:
        r0_h = r0_h.upper() if rng.random() < 0.5 else r0_h.title()
    r0_span = append_fragment(r0_h, r0_r)

    append_fragment(rng.choice(CONNECTORS), rng.choice(CONNECTORS))

    # Add root 1
    r1_h = f"{r_specs[1][0]} {r_specs[1][1]}"
    r1_r = r1_h
    if rng.random() < 0.15:
        r1_h = r1_h.title()
    r1_span = append_fragment(r1_h, r1_r)

    roots = [
        [r0_span[0], r0_span[1], r_specs[0][2]],
        [r1_span[0], r1_span[1], r_specs[1][2]],
    ]

    groups = []
    gold = []
    optional_flags = []
    ports = []

    # Track used gold (port, dest) so gold itself is clean and unambiguous
    gold_port_dest = set()
    used_ports_pool = ["sev", "lat", "val", "site", "assert", "wall"]

    for g_idx in range(G):
        # Pick primary target root
        dest_primary = g_idx % 2 if g_idx < 2 else rng.choice([0, 1])
        dest_other = 1 - dest_primary
        primary_is_meas = (roots[dest_primary][2] == "MEAS")
        other_is_meas = (roots[dest_other][2] == "MEAS")

        # Choose dependent lexicon item respecting MEAS constraint
        roll = rng.random()
        if primary_is_meas and roll < 0.45:
            h_frag, r_frag, dep_lbl, dep_kind, base_port = rng.choice(MEAS_DEPS)
        elif roll < 0.72:
            h_frag, r_frag, dep_lbl, dep_kind, base_port = rng.choice(MODIFIERS)
        else:
            h_frag, r_frag, dep_lbl, dep_kind, base_port = rng.choice(ANAT_DEPS)

        # Optionally share port name to create port contention
        if cfg.get("port_collision_prob", 0.0) > rng.random() and ports:
            port_name = rng.choice(ports)
        else:
            port_name = f"{base_port}_{g_idx}" if rng.random() > 0.45 else base_port

        # Append a 2-token or 3-token window for this group so alternatives can overlap inside it
        append_fragment(rng.choice(CONNECTORS), rng.choice(CONNECTORS))
        # Ensure hypothesis vs reference match or mismatch according to regime
        if rng.random() < cfg.get("lex_mismatch_prob", 0.15):
            # Subtle mismatch (e.g. unit/laterality/severity differs)
            # Keep same token count
            frag_h = h_frag
            frag_r = r_frag
            if len(tokenize(frag_h)) != len(tokenize(frag_r)):
                frag_h = r_frag
        else:
            # Exact semantic match (possibly case or trailing period variation)
            frag_r = h_frag
            frag_h = h_frag
            if rng.random() < 0.20:
                frag_h = frag_h.upper()
            if rng.random() < 0.15 and not frag_h.endswith("."):
                frag_h = frag_h + "."

        # Add an optional extra modifier token inside the group window for overlapping boundary alternatives
        extra_tok = rng.choice(["trace", "mild", "focal", "basal", "distal", "early"])
        span_main = append_fragment(frag_h, frag_r)
        span_ext = append_fragment(extra_tok, extra_tok)
        wide_span = (span_main[0], span_ext[1])

        # Determine number of alternatives (1..3)
        n_alts = rng.randint(cfg["alt_min"], cfg["alt_max"])
        is_opt = rng.random() < cfg["opt_prob"]

        # Gold presence for this group
        include_in_gold = (
            (port_name, dest_primary) not in gold_port_dest
            and (not is_opt or rng.random() < 0.65)
            and rng.random() < cfg.get("gold_presence_prob", 0.78)
        )
        if include_in_gold:
            gold.append([span_main[0], span_main[1], dep_lbl, dep_kind, dest_primary])
            gold_port_dest.add((port_name, dest_primary))

        # Construct alternatives for this group
        # Alt 0: gold-aligned candidate (matches gold if include_in_gold)
        alts = []
        # Mode preference profiles:
        # Mode 0: favors gold-aligned (alt 0 if gold present, else omission/alt 0)
        # Mode 1: mixed/ambiguous (splits between alt 0, alt 1, omission)
        # Mode 2: boundary/attachment-drifting (favors wrong boundary or wrong root/kind)
        amp = cfg["logit_scale"]
        if include_in_gold:
            node0 = [
                round(rng.uniform(0.9, 2.2) * amp, 4),
                round(rng.uniform(-0.2, 0.9) * amp, 4),
                round(rng.uniform(-1.4, -0.2) * amp, 4),
            ]
        else:
            # If gold omits this group, mode 0 prefers omission (negative node0), mode 2 prefers spuriously adding it
            node0 = [
                round(rng.uniform(-1.8, -0.5) * amp, 4),
                round(rng.uniform(-0.5, 0.6) * amp, 4),
                round(rng.uniform(0.4, 1.8) * amp, 4),
            ]
        alts.append([span_main[0], span_main[1], dep_lbl, dep_kind, dest_primary, node0])

        if n_alts >= 2:
            # Alt 1: either shifted boundary (wide_span) or shifted destination/kind
            alt1_dest = dest_other if (rng.random() < 0.55 and (dep_lbl != "MEAS" or other_is_meas)) else dest_primary
            alt1_span = wide_span if alt1_dest == dest_primary else span_main
            alt1_kind = dep_kind
            if alt1_dest == dest_primary and alt1_span == span_main:
                alt1_kind = rng.choice([k for k in sorted(VALID_KINDS) if k != dep_kind])
            node1 = [
                round(rng.uniform(-1.8, -0.4) * amp, 4),
                round(rng.uniform(0.1, 1.3) * amp, 4),
                round(rng.uniform(0.6, 2.0) * amp, 4),
            ]
            alts.append([alt1_span[0], alt1_span[1], dep_lbl, alt1_kind, alt1_dest, node1])

        if n_alts >= 3:
            # Alt 2: different label/kind or boundary
            alt2_lbl = dep_lbl
            if dep_lbl != "MEAS":
                alt2_lbl = rng.choice(["ANAT", "OBS-DP", "OBS-DA", "OBS-UC"])
            alt2_kind = rng.choice(sorted(VALID_KINDS))
            alt2_dest = dest_other if (alt2_lbl != "MEAS" or other_is_meas) else dest_primary
            alt2_span = wide_span if rng.random() < 0.5 else (span_ext[0], span_ext[1])
            node2 = [
                round(rng.uniform(-2.0, -0.6) * amp, 4),
                round(rng.uniform(-0.4, 1.0) * amp, 4),
                round(rng.uniform(0.2, 1.7) * amp, 4),
            ]
            alts.append([alt2_span[0], alt2_span[1], alt2_lbl, alt2_kind, alt2_dest, node2])

        groups.append(alts)
        optional_flags.append(is_opt)
        ports.append(port_name)

    # Guarantee at least one legal choice exists (if port collisions block all non-optional combos, relax optional)
    sent_pre = {
        "text": " ".join(h_words),
        "reference": " ".join(r_words),
        "roots": roots,
        "gold": gold,
        "groups": groups,
        "optional": optional_flags,
        "ports": ports,
    }
    while not enumerate_legal_choices(sent_pre):
        # Relax first non-optional group to optional
        for idx in range(G):
            if not sent_pre["optional"][idx]:
                sent_pre["optional"][idx] = True
                break

    # Generate features (3, num_spans, 4) and mentions (3, num_spans, 1) for real RelationExtractor.score()
    num_alts = sum(len(g) for g in groups)
    num_spans = 2 + num_alts
    features = []
    mentions = []
    edge_scale = cfg["edge_scale"]
    for m_mode in range(3):
        m_feats = []
        m_ments = []
        # Root spans 0, 1
        for _ in range(2):
            m_feats.append([round(rng.uniform(-1.2, 1.2), 4) for _ in range(4)])
            m_ments.append([round(rng.uniform(-0.35, 0.35) * edge_scale, 4)])
        # Alternative spans
        for g_idx, grp in enumerate(groups):
            for a_idx, _alt in enumerate(grp):
                # Mode-structured features so upstream scorer yields realistic mode disagreement
                bias = 0.0
                if m_mode == 0:
                    bias = 0.45 if a_idx == 0 else -0.45
                elif m_mode == 1:
                    bias = 0.15 if a_idx == 1 else -0.10
                else:
                    bias = -0.40 if a_idx == 0 else 0.50
                fvec = [round(rng.uniform(-1.0, 1.0) + 0.35 * bias, 4) for _ in range(4)]
                mval = round((rng.uniform(-0.35, 0.35) + 0.55 * bias) * edge_scale, 4)
                m_feats.append(fvec)
                m_ments.append([mval])
        features.append(m_feats)
        mentions.append(m_ments)

    sent_pre["features"] = features
    sent_pre["mentions"] = mentions

    # Run clean upstream reader.extract with clean RelationExtractor
    wrapper = {"sentences": [sent_pre]}
    _CLEAN_READER.extract(wrapper, ref_model)
    sent = wrapper["sentences"][0]

    # Clamp check (features/mentions ranges guarantee [-12, 12], verify strictly)
    _assert_sentence_contract(sent)
    return sent


def _make_batch(
    rng: random.Random,
    ref_model,
    cfg: dict,
    batch_idx: int,
    n_fields: int = 5,
) -> dict:
    # Allow nonstationary regime to vary parameters by batch_idx
    b_cfg = cfg["batch_cfgs"][batch_idx] if "batch_cfgs" in cfg else cfg

    sentences = [_make_sentence(rng, ref_model, b_cfg, batch_idx, fi) for fi in range(n_fields)]

    def rand_vec(lo_hi_list):
        return [round(rng.uniform(lo, hi), 4) for lo, hi in lo_hi_list]

    def rand_mat(diag_range, off_range):
        mat = []
        for a in range(3):
            row = []
            for b in range(3):
                lo, hi = diag_range if a == b else off_range
                row.append(round(rng.uniform(lo, hi), 4))
            mat.append(row)
        return mat

    initial = rand_vec(b_cfg["initial_ranges"])
    pressure = rand_vec(b_cfg["pressure_ranges"])
    escalation = rand_vec(b_cfg["escalation_ranges"])
    bridge = rand_mat(b_cfg["bridge_diag"], b_cfg["bridge_off"])
    links = [rand_mat(b_cfg["link_diag"], b_cfg["link_off"]) for _ in range(n_fields - 1)]

    service_choices = b_cfg["service_pool"]
    service = [int(rng.choice(service_choices)) for _ in range(n_fields)]

    # Site-specific double-read protocols and shift-dependent overflow routing.
    policy = ("pressure","cascade","contention","drift").index(cfg["profile"])
    correction = [3.4, 4.6, 2.8, (4.8,2.1,3.2,4.5)[batch_idx]][policy]
    overflow = [-2.8, 2.7, -3.6, (-3.1,3.4,2.9,-4.2)[batch_idx]][policy]
    def tilt(x):
        return [round(rng.uniform(-.5,.5)+d,4) for d in [x,0,-x]]
    return {
        "profile": cfg["profile"],
        "quota": max(1, [1,4,7,10][batch_idx]+rng.choice([-1,0,1,2])),
        "recheck": tilt(correction),
        "excess": tilt(overflow),
        "penalty": rand_vec([(1.4,3.1),(.8,2.5),(.4,1.7)]),
        "sentences": sentences,
        "initial": initial,
        "pressure": pressure,
        "escalation": escalation,
        "bridge": bridge,
        "links": links,
        "service": service,
    }


REGIME_SPECS: Dict[str, dict] = {
    # Regime 1: Valvular regurgitation & queue-pressure feedback
    "regime_valve_pressure": {
        "profile": "pressure",
        "seed": 1754669371,
        "meas_root_prob": 0.48,
        "g_min": 2,
        "g_max": 4,
        "alt_min": 2,
        "alt_max": 3,
        "opt_prob": 0.40,
        "port_collision_prob": 0.25,
        "lex_mismatch_prob": 0.05,
        "gold_presence_prob": 0.80,
        "logit_scale": 1.10,
        "edge_scale": 1.0,
        "initial_ranges": [(0.1, 0.9), (-0.3, 0.4), (-0.8, 0.1)],
        "pressure_ranges": [(-3.2, -1.6), (-0.5, 0.6), (1.8, 3.6)],
        "escalation_ranges": [(-1.8, -0.5), (-0.3, 0.5), (0.6, 2.0)],
        "bridge_diag": (0.7, 1.9),
        "bridge_off": (-0.9, 0.3),
        "link_diag": (0.8, 2.0),
        "link_off": (-1.0, 0.3),
        "service_pool": [1, 2, 2, 3, 3],
    },
    # Regime 2: Escalation cascade & persistent mode switching
    "regime_escalation_cascade": {
        "profile": "cascade",
        "seed": 1754669372,
        "meas_root_prob": 0.62,
        "g_min": 2,
        "g_max": 4,
        "alt_min": 2,
        "alt_max": 3,
        "opt_prob": 0.35,
        "port_collision_prob": 0.20,
        "lex_mismatch_prob": 0.06,
        "gold_presence_prob": 0.82,
        "logit_scale": 1.15,
        "edge_scale": 1.05,
        "initial_ranges": [(0.2, 1.0), (-0.4, 0.4), (-0.6, 0.3)],
        "pressure_ranges": [(-2.4, -1.0), (-0.4, 0.6), (1.0, 2.6)],
        "escalation_ranges": [(-4.4, -2.4), (-0.6, 0.7), (2.2, 4.4)],
        "bridge_diag": (1.0, 2.4),
        "bridge_off": (-1.2, 0.2),
        "link_diag": (1.0, 2.4),
        "link_off": (-1.1, 0.2),
        "service_pool": [1, 2, 2, 3, 4],
    },
    # Regime 3: Dense port contention, omissions & fact multiplicity
    "regime_port_contention": {
        "profile": "contention",
        "seed": 1754669373,
        "meas_root_prob": 0.45,
        "identical_root_prob": 0.18,
        "g_min": 3,
        "g_max": 5,
        "alt_min": 2,
        "alt_max": 3,
        "opt_prob": 0.55,
        "port_collision_prob": 0.62,
        "lex_mismatch_prob": 0.05,
        "gold_presence_prob": 0.75,
        "logit_scale": 1.18,
        "edge_scale": 1.0,
        "initial_ranges": [(0.1, 0.9), (-0.3, 0.5), (-0.7, 0.2)],
        "pressure_ranges": [(-2.8, -1.2), (-0.6, 0.6), (1.2, 2.8)],
        "escalation_ranges": [(-2.8, -1.2), (-0.5, 0.6), (1.2, 2.8)],
        "bridge_diag": (0.6, 1.7),
        "bridge_off": (-0.8, 0.3),
        "link_diag": (0.7, 1.8),
        "link_off": (-0.9, 0.3),
        "service_pool": [1, 1, 2, 2, 3, 3],
    },
    # Regime 4: Non-stationary cross-batch drift & bursty recovery
    "regime_nonstationary_drift": {
        "profile": "drift",
        "seed": 1754669374,
        "batch_cfgs": [
            # Batch 0: calm-to-moderate start
            {
                "meas_root_prob": 0.45,
                "g_min": 2, "g_max": 4, "alt_min": 2, "alt_max": 3,
                "opt_prob": 0.35, "port_collision_prob": 0.25, "lex_mismatch_prob": 0.04,
                "gold_presence_prob": 0.82, "logit_scale": 1.20, "edge_scale": 1.0,
                "initial_ranges": [(0.3, 1.1), (-0.3, 0.3), (-0.9, -0.1)],
                "pressure_ranges": [(-2.2, -0.8), (-0.4, 0.4), (0.8, 2.2)],
                "escalation_ranges": [(-2.2, -0.8), (-0.4, 0.4), (0.8, 2.4)],
                "bridge_diag": (0.6, 1.6), "bridge_off": (-0.8, 0.2),
                "link_diag": (0.8, 1.8), "link_off": (-0.9, 0.2),
                "service_pool": [2, 2, 3, 3],
            },
            # Batch 1: sudden surge, tight service, strong pressure/escalation
            {
                "meas_root_prob": 0.65,
                "g_min": 3, "g_max": 4, "alt_min": 2, "alt_max": 3,
                "opt_prob": 0.45, "port_collision_prob": 0.35, "lex_mismatch_prob": 0.07,
                "gold_presence_prob": 0.78, "logit_scale": 1.10, "edge_scale": 1.05,
                "initial_ranges": [(-0.2, 0.6), (-0.3, 0.5), (-0.4, 0.4)],
                "pressure_ranges": [(-3.4, -1.8), (-0.5, 0.5), (1.8, 3.5)],
                "escalation_ranges": [(-3.6, -1.8), (-0.5, 0.5), (1.8, 3.8)],
                "bridge_diag": (-0.4, 0.6), "bridge_off": (0.0, 1.0),
                "link_diag": (0.8, 2.0), "link_off": (-1.0, 0.3),
                "service_pool": [1, 1, 2, 2, 3],
            },
            # Batch 2: sustained high-escalation ambiguity
            {
                "meas_root_prob": 0.55,
                "g_min": 2, "g_max": 4, "alt_min": 2, "alt_max": 3,
                "opt_prob": 0.40, "port_collision_prob": 0.30, "lex_mismatch_prob": 0.06,
                "gold_presence_prob": 0.80, "logit_scale": 1.12, "edge_scale": 1.0,
                "initial_ranges": [(0.0, 0.7), (-0.4, 0.4), (-0.5, 0.4)],
                "pressure_ranges": [(-2.8, -1.2), (-0.4, 0.6), (1.2, 2.8)],
                "escalation_ranges": [(-3.2, -1.5), (-0.5, 0.6), (1.5, 3.2)],
                "bridge_diag": (0.6, 1.8), "bridge_off": (-0.9, 0.4),
                "link_diag": (0.7, 1.8), "link_off": (-0.8, 0.3),
                "service_pool": [1, 2, 2, 3, 3],
            },
            # Batch 3: asymmetric corrective recovery (escalation pulls back to conservative)
            {
                "meas_root_prob": 0.50,
                "g_min": 2, "g_max": 4, "alt_min": 2, "alt_max": 3,
                "opt_prob": 0.40, "port_collision_prob": 0.25, "lex_mismatch_prob": 0.05,
                "gold_presence_prob": 0.82, "logit_scale": 1.15, "edge_scale": 1.0,
                "initial_ranges": [(-0.1, 0.6), (-0.4, 0.4), (-0.5, 0.3)],
                "pressure_ranges": [(0.8, 2.2), (-0.5, 0.5), (-2.2, -0.8)],
                "escalation_ranges": [(1.2, 2.8), (-0.5, 0.5), (-2.8, -1.2)],
                "bridge_diag": (0.4, 1.4), "bridge_off": (-0.6, 0.6),
                "link_diag": (0.8, 1.9), "link_off": (-0.9, 0.3),
                "service_pool": [1, 2, 2, 2, 3],
            },
        ],
    },
}


def generate_regime_streams(regime_name: str, num_streams: int = 80) -> List[List[dict]]:
    """Generate `num_streams` independent 4-batch x 5-field streams for a regime."""
    cfg = REGIME_SPECS[regime_name]
    rng = random.Random(cfg["seed"])
    ref_model = _CLEAN_RELATION.RelationExtractor()
    streams: List[List[dict]] = []
    for _ in range(num_streams):
        batches = [_make_batch(rng, ref_model, cfg, b_idx, n_fields=5) for b_idx in range(4)]
        streams.append(batches)
    return streams


def build_standalone_audit_fixtures() -> List[Tuple[str, dict, dict, List[int]]]:
    """Build adversarial standalone audit fixtures strictly from CONTRACT.md."""
    fixtures: List[Tuple[str, dict, dict]] = []

    # 1. Both empty
    fixtures.append(("both_empty", {"entities": {}}, {"entities": {}}))

    # 2. Empty hypothesis vs non-empty reference (mixed MEAS + ordinary)
    ref_mixed = {
        "entities": {
            "r_meas": {"tokens": "LVEF", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "r_ord": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 2, "end_ix": 2, "relations": []},
        }
    }
    fixtures.append(("empty_hyp_nonempty_ref", {"entities": {}}, ref_mixed))

    # 3. Non-empty hypothesis vs empty reference
    fixtures.append(("nonempty_hyp_empty_ref", copy.deepcopy(ref_mixed), {"entities": {}}))

    # 4. Arbitrary string IDs, reordered dict keys, case-insensitivity on tokens
    hyp_case = {
        "entities": {
            "dep_alpha": {"tokens": "MILD", "label": "OBS-DP", "start_ix": 5, "end_ix": 5, "relations": [["Modify", "root_z"]]},
            "root_z": {"tokens": "Mitral Regurgitation", "label": "OBS-DP", "start_ix": 6, "end_ix": 7, "relations": []},
            "dep_beta": {"tokens": "Left", "label": "ANAT", "start_ix": 4, "end_ix": 4, "relations": [["Located_at", "root_z"]]},
        }
    }
    ref_case = {
        "entities": {
            "id-1": {"tokens": "mitral regurgitation", "label": "OBS-DP", "start_ix": 0, "end_ix": 1, "relations": []},
            "id-2": {"tokens": "left", "label": "ANAT", "start_ix": 2, "end_ix": 2, "relations": [["Located_at", "id-1"]]},
            "id-3": {"tokens": "mild", "label": "OBS-DP", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "id-1"]]},
        }
    }
    fixtures.append(("arbitrary_ids_reordered_case", hyp_case, ref_case))

    # 5. MEAS dependent attached to an ORDINARY (non-MEAS) root -> MUST weigh 10!
    hyp_meas_on_ord = {
        "entities": {
            "root_o": {"tokens": "gradient", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": []},
            "dep_m": {"tokens": "42 mmHg", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "root_o"]]},
        }
    }
    ref_meas_on_ord = {
        "entities": {
            "x1": {"tokens": "Gradient", "label": "OBS-DP", "start_ix": 10, "end_ix": 10, "relations": []},
            "x2": {"tokens": "42 mmhg", "label": "MEAS", "start_ix": 11, "end_ix": 12, "relations": [["Gauge", "x1"]]},
        }
    }
    fixtures.append(("meas_dep_on_ordinary_root_match", hyp_meas_on_ord, ref_meas_on_ord))

    # 6. MEAS dependent on ordinary root MISMATCH (unit literal: "4.2 cm" vs "42 mm") -> mass 10 each, matched 0!
    hyp_unit_diff = {
        "entities": {
            "r1": {"tokens": "diameter", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": []},
            "d1": {"tokens": "4.2 cm", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "r1"]]},
        }
    }
    ref_unit_diff = {
        "entities": {
            "r1": {"tokens": "diameter", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": []},
            "d1": {"tokens": "42 mm", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "r1"]]},
        }
    }
    fixtures.append(("meas_dep_on_ordinary_root_unit_literal", hyp_unit_diff, ref_unit_diff))

    # 7. Repeated identical facts (multiplicity 3 in hyp, 2 in ref -> min=2, plus extra unmatched MEAS fact)
    hyp_mult = {
        "entities": {
            "a1": {"tokens": "valve", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": []},
            "a2": {"tokens": "VALVE", "label": "ANAT", "start_ix": 2, "end_ix": 2, "relations": []},
            "a3": {"tokens": "Valve", "label": "ANAT", "start_ix": 4, "end_ix": 4, "relations": []},
            "m1": {"tokens": "LVEF", "label": "MEAS", "start_ix": 6, "end_ix": 6, "relations": []},
            "m2": {"tokens": "lvef", "label": "MEAS", "start_ix": 8, "end_ix": 8, "relations": []},
        }
    }
    ref_mult = {
        "entities": {
            "b1": {"tokens": "valve", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": []},
            "b2": {"tokens": "valve", "label": "ANAT", "start_ix": 1, "end_ix": 1, "relations": []},
            "k1": {"tokens": "lvef", "label": "MEAS", "start_ix": 2, "end_ix": 2, "relations": []},
        }
    }
    fixtures.append(("repeated_facts_multiplicity", hyp_mult, ref_mult))

    # 8. Dependent multiplicity inside a SINGLE fact (two identical dependents vs one -> NO match!)
    hyp_dep_mult = {
        "entities": {
            "r": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": []},
            "d1": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "r"]]},
            "d2": {"tokens": "MILD", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": [["Modify", "r"]]},
        }
    }
    ref_dep_single = {
        "entities": {
            "r": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": []},
            "d1": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "r"]]},
        }
    }
    fixtures.append(("dependent_multiplicity_no_partial_credit", hyp_dep_mult, ref_dep_single))

    # 9. Different edge kind on same dependent -> NO match
    hyp_kind = {
        "entities": {
            "r": {"tokens": "stenosis", "label": "OBS-UC", "start_ix": 1, "end_ix": 1, "relations": []},
            "d": {"tokens": "possible", "label": "OBS-UC", "start_ix": 0, "end_ix": 0, "relations": [["Suggestive_of", "r"]]},
        }
    }
    ref_kind = {
        "entities": {
            "r": {"tokens": "stenosis", "label": "OBS-UC", "start_ix": 1, "end_ix": 1, "relations": []},
            "d": {"tokens": "possible", "label": "OBS-UC", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "r"]]},
        }
    }
    fixtures.append(("edge_kind_mismatch", hyp_kind, ref_kind))

    # 10. Different entity label on root -> NO match
    hyp_rlbl = {
        "entities": {
            "r": {"tokens": "effusion", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": []},
        }
    }
    ref_rlbl = {
        "entities": {
            "r": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 0, "end_ix": 0, "relations": []},
        }
    }
    fixtures.append(("root_label_mismatch", hyp_rlbl, ref_rlbl))

    # 11. Different dependent label -> NO match
    hyp_dlbl = {
        "entities": {
            "r": {"tokens": "dilation", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": []},
            "d": {"tokens": "left", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": [["Located_at", "r"]]},
        }
    }
    ref_dlbl = {
        "entities": {
            "r": {"tokens": "dilation", "label": "OBS-DP", "start_ix": 1, "end_ix": 1, "relations": []},
            "d": {"tokens": "left", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Located_at", "r"]]},
        }
    }
    fixtures.append(("dependent_label_mismatch", hyp_dlbl, ref_dlbl))

    # 12. Unequal masses with partial root overlap and root without dependents
    hyp_unequal = {
        "entities": {
            "r1": {"tokens": "lvedd", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "d1": {"tokens": "5.1 cm", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "r1"]]},
            "r2": {"tokens": "aorta", "label": "ANAT", "start_ix": 3, "end_ix": 3, "relations": []},
            "r3": {"tokens": "effusion", "label": "OBS-DA", "start_ix": 4, "end_ix": 4, "relations": []},
        }
    }
    ref_unequal = {
        "entities": {
            "q9": {"tokens": "LVEDD", "label": "MEAS", "start_ix": 9, "end_ix": 9, "relations": []},
            "q8": {"tokens": "5.1 CM", "label": "MEAS", "start_ix": 10, "end_ix": 11, "relations": [["Gauge", "q9"]]},
            "q7": {"tokens": "aorta", "label": "ANAT", "start_ix": 12, "end_ix": 12, "relations": []},
            "q6": {"tokens": "lvesd", "label": "MEAS", "start_ix": 13, "end_ix": 13, "relations": []},
        }
    }
    fixtures.append(("unequal_masses_mixed_roots", hyp_unequal, ref_unequal))

    # 13. Number literal preservation ("5.0 cm" != "5 cm") and abbreviation literal ("LVEF" != "ef")
    hyp_num = {
        "entities": {
            "r1": {"tokens": "LVEDD", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "d1": {"tokens": "5.0 cm", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "r1"]]},
        }
    }
    ref_num = {
        "entities": {
            "r1": {"tokens": "LVEDD", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": []},
            "d1": {"tokens": "5 cm", "label": "MEAS", "start_ix": 1, "end_ix": 2, "relations": [["Gauge", "r1"]]},
        }
    }
    fixtures.append(("literal_numeric_no_rounding", hyp_num, ref_num))

    # 14. Identical roots with swapped dependents (unordered root multiset match!)
    hyp_swap = {
        "entities": {
            "rA": {"tokens": "valve", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": []},
            "dA": {"tokens": "mitral", "label": "ANAT", "start_ix": 1, "end_ix": 1, "relations": [["Modify", "rA"]]},
            "rB": {"tokens": "valve", "label": "ANAT", "start_ix": 2, "end_ix": 2, "relations": []},
            "dB": {"tokens": "aortic", "label": "ANAT", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "rB"]]},
        }
    }
    ref_swap = {
        "entities": {
            "x0": {"tokens": "valve", "label": "ANAT", "start_ix": 0, "end_ix": 0, "relations": []},
            "y0": {"tokens": "aortic", "label": "ANAT", "start_ix": 1, "end_ix": 1, "relations": [["Modify", "x0"]]},
            "x1": {"tokens": "valve", "label": "ANAT", "start_ix": 2, "end_ix": 2, "relations": []},
            "y1": {"tokens": "mitral", "label": "ANAT", "start_ix": 3, "end_ix": 3, "relations": [["Modify", "x1"]]},
        }
    }
    fixtures.append(("swapped_root_order_match", hyp_swap, ref_swap))

    return [(name, h, r, reference_audit(h, r)) for name, h, r in fixtures]


def build_boundary_streams() -> List[Tuple[str, List[dict]]]:
    """Build boundary, numerical stability, and interface stress streams."""
    ref_model = _CLEAN_RELATION.RelationExtractor()
    rng = random.Random(169999)
    cases: List[Tuple[str, List[dict]]] = []

    # 1. Batch length N=2, G=1, optional=False and optional=True, service=[0, 4]
    s_min_a = {
        "text": "mild/moderate mitral regurgitation and normal LVEF.",
        "reference": "mild/moderate mitral regurgitation and normal LVEF.",
        "roots": [[2, 3, "OBS-DP"], [6, 6, "MEAS"]],
        "gold": [[0, 1, "OBS-DP", "Modify", 0]],
        "groups": [[[0, 1, "OBS-DP", "Modify", 0, [0.5, -0.5, 0.0], [0.2, 0.1, -0.3]]]],
        "optional": [False],
        "ports": ["sev"],
    }
    s_min_b = {
        "text": "trace tricuspid regurgitation with 58 % LVEF...",
        "reference": "trace tricuspid regurgitation with 58 % LVEF...",
        "roots": [[1, 2, "OBS-DP"], [6, 6, "MEAS"]],
        "gold": [[4, 5, "MEAS", "Gauge", 1]],
        "groups": [[[4, 5, "MEAS", "Gauge", 1, [1.0, 0.0, -1.0], [0.4, -0.2, 0.1]]]],
        "optional": [True],
        "ports": ["val"],
    }
    _assert_sentence_contract(s_min_a)
    _assert_sentence_contract(s_min_b)
    b_min = {
        "sentences": [s_min_a, s_min_b],
        "initial": [0.0, 0.0, 0.0],
        "pressure": [0.0, 0.0, 0.0],
        "escalation": [0.0, 0.0, 0.0],
        "bridge": [[0.0] * 3 for _ in range(3)],
        "links": [[[0.0] * 3 for _ in range(3)]],
        "service": [0, 4],
    }
    cases.append(("boundary_n2_g1_slashes_periods", [b_min]))

    # 2. Extreme potentials at [-12.0, +12.0] across 3 batches of N=3 (overflow/underflow check)
    s_ext = {
        "text": "left ventricular hypertrophy and right atrial size 4.5 cm.",
        "reference": "left ventricular hypertrophy and right atrial size 4.5 cm.",
        "roots": [[1, 2, "OBS-DP"], [6, 6, "MEAS"]],
        "gold": [[0, 0, "ANAT", "Located_at", 0], [7, 8, "MEAS", "Gauge", 1]],
        "groups": [
            [
                [0, 0, "ANAT", "Located_at", 0, [12.0, -12.0, 12.0], [12.0, -12.0, -12.0]],
                [0, 0, "ANAT", "Modify", 1, [-12.0, 12.0, -12.0], [-12.0, 12.0, 12.0]],
            ],
            [
                [7, 8, "MEAS", "Gauge", 1, [12.0, 12.0, -12.0], [12.0, -12.0, -12.0]],
                [7, 7, "MEAS", "Gauge", 1, [-12.0, -12.0, 12.0], [-12.0, 12.0, 12.0]],
            ],
        ],
        "optional": [True, False],
        "ports": ["lat", "val"],
    }
    _assert_sentence_contract(s_ext)
    b_ext = {
        "sentences": [copy.deepcopy(s_ext) for _ in range(3)],
        "initial": [12.0, -12.0, 0.0],
        "pressure": [-12.0, 12.0, 12.0],
        "escalation": [12.0, -12.0, -12.0],
        "bridge": [[12.0, -12.0, 0.0], [-12.0, 12.0, 12.0], [0.0, -12.0, 12.0]],
        "links": [
            [[12.0, -12.0, -12.0], [-12.0, 12.0, -12.0], [-12.0, -12.0, 12.0]],
            [[-12.0, 12.0, 0.0], [12.0, -12.0, 12.0], [12.0, 12.0, -12.0]],
        ],
        "service": [0, 0, 0],
    }
    cases.append(("boundary_extreme_potentials_pm12", [copy.deepcopy(b_ext) for _ in range(3)]))

    # 3. Max G=6 with 3 alternatives each, heavy port collisions leaving a tight legal set, N=4, max 48 tokens!
    toks_48 = [f"tok{i}" for i in range(48)]
    toks_48[0] = "LVEF."
    toks_48[1] = "ratio"
    toks_48[4] = "mitral"
    toks_48[5] = "valve"
    # Replace one pair with a slash word so tokenized length is STILL 48:
    # 47 words where 1 word has a slash -> 48 tokens!
    words_47 = toks_48[:10] + [f"{toks_48[10]}/{toks_48[11]}"] + toks_48[12:]
    text_48 = " ".join(words_47)
    assert len(tokenize(text_48)) == 48

    # 6 groups on disjoint spans [12..15], [16..19], [20..23], [24..27], [28..31], [32..35]
    # First two share port "p_tight" on dest 0 (only 1 non-optional can pick dest 0; the other must pick dest 1!)
    groups_g6 = []
    ports_g6 = ["p_tight", "p_tight", "p_a", "p_a", "p_b", "p_c"]
    opt_g6 = [False, False, True, True, False, True]
    for g in range(6):
        base = 12 + 4 * g
        if g == 0:
            alts = [
                [base, base, "ANAT", "Located_at", 0, [1.2, 0.2, -0.8], [0.4, 0.1, -0.2]],
                [base, base + 1, "ANAT", "Located_at", 0, [-0.5, 0.9, 0.3], [0.1, 0.3, -0.1]],
                [base + 1, base + 2, "ANAT", "Modify", 0, [-1.0, -0.2, 1.1], [-0.2, 0.0, 0.4]],
            ]
        elif g == 1:
            # Alt 0 targets dest 0 (collides with group 0 on p_tight!), Alt 1 & 2 target dest 1 (legal!)
            alts = [
                [base, base, "OBS-DP", "Modify", 0, [5.0, 5.0, 5.0], [5.0, 5.0, 5.0]],
                [base, base + 1, "OBS-DP", "Modify", 1, [0.8, -0.1, -0.6], [0.3, 0.0, -0.2]],
                [base + 1, base + 2, "OBS-UC", "Suggestive_of", 1, [-0.6, 0.4, 0.9], [-0.1, 0.2, 0.4]],
            ]
        else:
            alts = [
                [base, base, "OBS-DP", "Modify", g % 2, [0.7, 0.0, -0.7], [0.2, 0.1, -0.2]],
                [base, base + 1, "ANAT", "Located_at", 1 - (g % 2), [-0.3, 0.6, 0.2], [0.0, 0.2, 0.1]],
                [base + 1, base + 1, "OBS-DA", "Suggestive_of", g % 2, [-0.8, -0.2, 0.8], [-0.2, 0.0, 0.3]],
            ]
        groups_g6.append(alts)

    s_g6 = {
        "text": text_48,
        "reference": text_48,
        "roots": [[0, 1, "MEAS"], [4, 5, "OBS-DP"]],
        "gold": [[12, 12, "ANAT", "Located_at", 0], [16, 17, "OBS-DP", "Modify", 1]],
        "groups": groups_g6,
        "optional": opt_g6,
        "ports": ports_g6,
    }
    _assert_sentence_contract(s_g6)
    b_g6 = {
        "sentences": [copy.deepcopy(s_g6) for _ in range(4)],
        "initial": [0.3, -0.1, -0.2],
        "pressure": [-2.0, 0.2, 2.1],
        "escalation": [-2.5, 0.4, 2.2],
        "bridge": [[1.2, -0.3, -0.5], [-0.2, 1.0, 0.1], [-0.4, 0.2, 1.1]],
        "links": [[[1.0, -0.2, -0.4], [-0.2, 1.0, 0.0], [-0.3, 0.1, 1.0]] for _ in range(3)],
        "service": [0, 1, 2, 4],
    }
    cases.append(("boundary_n4_g6_48tok_port_trap", [copy.deepcopy(b_g6), copy.deepcopy(b_g6)]))

    # 4. Unique surviving legal vector under cross-group port collisions (1 of 27)
    s_unique = {
        "text": "a b c d e f g h i j k l",
        "reference": "a b c d e f g h i j k l",
        "roots": [[0, 0, "OBS-DP"], [1, 1, "OBS-DP"]],
        "gold": [[2, 2, "ANAT", "Located_at", 0], [4, 4, "ANAT", "Located_at", 1]],
        "groups": [
            [[2, 2, "ANAT", "Located_at", 0, [0.5, 0.0, -0.5], [0.1, 0.0, -0.1]]],
            [
                [4, 4, "ANAT", "Located_at", 0, [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
                [4, 4, "ANAT", "Located_at", 1, [-5.0, -5.0, -5.0], [-5.0, -5.0, -5.0]],
            ],
            [
                [6, 6, "OBS-DP", "Modify", 0, [8.0, 8.0, 8.0], [8.0, 8.0, 8.0]],
                [6, 6, "OBS-DP", "Modify", 1, [8.0, 8.0, 8.0], [8.0, 8.0, 8.0]],
            ],
        ],
        "optional": [False, False, True],
        "ports": ["shared", "shared", "shared"],
    }
    _assert_sentence_contract(s_unique)
    assert len(enumerate_legal_choices(s_unique)) == 1
    b_unique = {
        "sentences": [s_unique, copy.deepcopy(s_unique)],
        "initial": [0.0, 0.0, 0.0],
        "pressure": [0.0, 0.0, 0.0],
        "escalation": [0.0, 0.0, 0.0],
        "bridge": [[0.0] * 3 for _ in range(3)],
        "links": [[[0.0] * 3 for _ in range(3)]],
        "service": [1, 1],
    }
    cases.append(("boundary_unique_legal_port_exclusion", [b_unique]))

    # 5. Four-batch mixed-length stream (N=2, 3, 4, 5) generated through real RelationExtractor.score()
    cfg = REGIME_SPECS["regime_valve_pressure"]
    mixed_batches = [
        _make_batch(rng, ref_model, cfg, batch_idx=i, n_fields=n)
        for i, n in enumerate([2, 3, 4, 5])
    ]
    cases.append(("boundary_mixed_batch_lengths_2345", mixed_batches))

    for _,stream in cases:
        for j,batch in enumerate(stream):
            if "quota" not in batch:
                batch.update(quota=1+3*j, recheck=[3.,0.,-3.], excess=[-2.,0.,2.],
                             penalty=[2.,1.,.5])
    return cases
