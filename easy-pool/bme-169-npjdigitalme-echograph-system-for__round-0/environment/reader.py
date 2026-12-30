"""Adapter between candidate annotations and the legacy report interface."""
from utils import get_entity, tokenize

KINDS = ['Modify', 'Gauge', 'Located_at', 'Suggestive_of']


def materialize(sentence, choices=None):
    text = sentence['reference' if choices is None else 'text']
    nodes = [list(root) for root in sentence['roots']]
    edges = []
    if choices is None:
        satellites = sentence['gold']
    else:
        satellites = [group[k][:5] for group, k in zip(sentence['groups'], choices)
                      if k != -1]
    for start, end, label, kind, dest in satellites:
        nodes.append([start, end, label])
        edges.append([start, end, *nodes[dest][:2], kind])
    return {'entities': get_entity(nodes, edges, tokenize(text))}


def extract(case, model):
    # Each mode has its own source and target features and mention scores.
    for s in case['sentences']:
        logits = model.score(s.pop('features'), s.pop('mentions')).tolist()
        i = 2
        for group in s['groups']:
            for alt in group:
                idx = 1 + KINDS.index(alt[3])
                alt.append([round(m[i][alt[4]][idx], 8) for m in logits])
                i += 1
    return case
