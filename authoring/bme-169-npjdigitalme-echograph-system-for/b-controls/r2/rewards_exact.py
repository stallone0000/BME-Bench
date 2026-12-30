"""Exact Round-2 rewards.py for controls 3, 4, 5, 6 (exact audit + exact legacy rewards)."""
from collections import Counter


def exact_entity_token_if_all_match_reward(
        hypothesis_annotation_list, reference_annotation_list
):
    candidates = []
    for annotation_list in [hypothesis_annotation_list, reference_annotation_list]:
        candidate = []
        for entity in annotation_list["entities"].values():
            if not entity["relations"]:
                candidate.append((entity["tokens"].lower(), entity["label"]))
            if entity["relations"]:
                candidate.extend([(entity["tokens"].lower(),
                                   entity["label"],
                                   r[0],
                                   annotation_list["entities"][r[1]]["tokens"].lower())
                                  for r in entity["relations"]]
                                 )
        candidate = set(candidate)
        candidates.append(candidate)

    hypothesis_relation_token_list, reference_relation_token_list = candidates
    precision = (
        sum([1 for x in hypothesis_relation_token_list if (x in reference_relation_token_list)])
        / len(hypothesis_relation_token_list)
        if len(hypothesis_relation_token_list) > 0
        else 0.0
    )
    recall = (
        sum([1 for x in reference_relation_token_list if (x in hypothesis_relation_token_list)])
        / len(reference_relation_token_list)
        if len(reference_relation_token_list) > 0
        else 0.0
    )
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def exact_entity_token_if_rel_exists_reward(
        hypothesis_annotation_list, reference_annotation_list
):
    candidates = []
    for annotation_list in [hypothesis_annotation_list, reference_annotation_list]:
        candidate = []
        for entity in annotation_list["entities"].values():
            if not entity["relations"]:
                candidate.append((entity["tokens"].lower(), entity["label"]))
            if entity["relations"]:
                candidate.append((entity["tokens"].lower(), entity["label"], True))
        candidate = set(candidate)
        candidates.append(candidate)

    hypothesis_relation_token_list, reference_relation_token_list = candidates
    precision = (
        sum([1 for x in hypothesis_relation_token_list if (x in reference_relation_token_list)])
        / len(hypothesis_relation_token_list)
        if len(hypothesis_relation_token_list) > 0
        else 0.0
    )
    recall = (
        sum([1 for x in reference_relation_token_list if (x in hypothesis_relation_token_list)])
        / len(reference_relation_token_list)
        if len(reference_relation_token_list) > 0
        else 0.0
    )
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def exact_entity_token_match_reward(
        hypothesis_annotation_list, reference_annotation_list
):
    candidates = []
    for annotation_list in [hypothesis_annotation_list, reference_annotation_list]:
        candidate = []
        for entity in annotation_list["entities"].values():
            candidate.append((entity["tokens"].lower(), entity["label"]))
        candidate = set(candidate)
        candidates.append(candidate)

    hypothesis_relation_token_list, reference_relation_token_list = candidates
    precision = (
        sum([1 for x in hypothesis_relation_token_list if (x in reference_relation_token_list)])
        / len(hypothesis_relation_token_list)
        if len(hypothesis_relation_token_list) > 0
        else 0.0
    )
    recall = (
        sum([1 for x in reference_relation_token_list if (x in hypothesis_relation_token_list)])
        / len(reference_relation_token_list)
        if len(reference_relation_token_list) > 0
        else 0.0
    )
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def _audit_facts(ann):
    ents = ann["entities"]
    roots = [eid for eid, e in ents.items() if not e["relations"]]
    deps = {rid: [] for rid in roots}
    for eid, e in ents.items():
        if e["relations"]:
            tl = e["tokens"].lower()
            lb = e["label"]
            for kind, tid in e["relations"]:
                if tid in deps:
                    deps[tid].append((tl, lb, kind))
    cnt = Counter()
    for rid in roots:
        re = ents[rid]
        dt = tuple(sorted(deps[rid]))
        cnt[(re["tokens"].lower(), re["label"], dt)] += 1
    return cnt


def _fweight(fk):
    if fk[1] == "MEAS":
        return 10
    for _t, lb, _k in fk[2]:
        if lb == "MEAS":
            return 10
    return 1


def compute_reward(hypothesis_annotation_list, reference_annotation_list, reward_level):
    assert reward_level in ["simple", "partial", "complete", "all", "audit"]
    if reward_level == "audit":
        hf = _audit_facts(hypothesis_annotation_list)
        rf = _audit_facts(reference_annotation_list)
        hm = sum(_fweight(k) * c for k, c in hf.items())
        rm = sum(_fweight(k) * c for k, c in rf.items())
        mm = sum(_fweight(k) * min(c, rf[k]) for k, c in hf.items() if k in rf)
        return [int(mm), int(hm), int(rm)]
    if (
        len(hypothesis_annotation_list["entities"].keys()) == 0
        or len(reference_annotation_list["entities"].keys()) == 0
    ):
        return (0., 0., 0.) if reward_level == "all" else 0.
    simple = exact_entity_token_match_reward(hypothesis_annotation_list, reference_annotation_list)
    partial = exact_entity_token_if_rel_exists_reward(hypothesis_annotation_list, reference_annotation_list)
    complete = exact_entity_token_if_all_match_reward(hypothesis_annotation_list, reference_annotation_list)
    all = (simple, partial, complete)
    return locals()[reward_level]
