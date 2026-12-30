"""Structural and reward fixtures."""
import math

KINDS = ["Modify", "Gauge", "Located_at", "Suggestive_of"]
LABELS = ["ANAT", "MEAS", "OBS-DP", "OBS-DA", "OBS-UC"]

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


def validate_contract_packet(packet, tokenize_fn):
    """Strictly assert every CONTRACT.md input invariant on a generated packet."""
    sents = packet["sentences"]
    N = len(sents)
    assert 2 <= N <= 5
    assert len(packet["service"]) == N
    assert all(type(c) is int and 0<=c<=4 for c in packet["service"])
    for vec in (packet["pressure"],packet["escalation"]):
        assert len(vec)==3 and all(-12<=x<=12 for x in vec)
    assert len(packet["initial"]) == 3
    assert all(math.isfinite(x) and -12.0 <= x <= 12.0 for x in packet["initial"])
    assert len(packet["links"]) == N - 1
    for mat in [packet["bridge"],*packet["links"]]:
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

    # 5. Exact 48-token sentence with slashes and trailing periods, N=5, G=6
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
    cases.append(("max_n5_g6_48tok", {
        "sentences": [s_48 for _ in range(5)],
        "initial": [0.3, -0.1, 0.2],
        "links": [[[1.5 if a == b else -0.6 for b in range(3)] for a in range(3)] for _ in range(4)],
    }))

    for _, c in cases:
        c.update(bridge=[[0.]*3 for _ in range(3)], pressure=[-1.,0.,2.],
                 escalation=[1.,0.,-1.], service=[1]*len(c['sentences']))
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

    measured = {"entities": {
        "root": dict(tokens="effusion",label="OBS-DP",start_ix=2,end_ix=2,relations=[]),
        "size": dict(tokens="12 mm",label="MEAS",start_ix=0,end_ix=1,relations=[["Gauge","root"]]),
    }}
    cases.append(("measurement_in_dependent", measured, measured, [10,10,10]))
    cases.append(("missing_field", {"entities":{}}, measured, [0,0,10]))
    return cases
