"""Patient-specific report graph and candidate retrieval."""
from collections import deque
from typing import Dict, Iterable, Set, Tuple
import math
import networkx as nx
import numpy as np

def add_or_get_node(graph: nx.Graph, name: str, **attrs) -> str:
    """Ensure a node exists and return its identifier."""
    if name is not None and not graph.has_node(name):
        graph.add_node(name, **attrs)
    return name

def _edge_importance(relation: str | None) -> float:
    """Map relation types to heuristic weights (stage 2 in survey)."""

    if not relation:
        return 0.2
    relation = relation.upper()
    if relation == "MENTIONS":
        return 1.0
    if relation.startswith("HAS_"):
        return 0.6
    if relation == "OCCURRED_ON":
        return 0.4
    if relation == "CO_OCCURS":
        return 0.35
    return 0.25


def _score_neighbor(current_score: float, relation: str | None, weight_attr: float | None) -> float:
    base = _edge_importance(relation)
    if weight_attr:
        base *= 1.0 + 0.1 * math.log1p(weight_attr)
    return current_score * base


def structural_expand_subgraph(
    graph: nx.Graph,
    seed_nodes: Iterable[str],
    max_depth: int = 2,
    max_nodes: int = 80,
) -> Tuple[Set[str], Dict[str, float]]:
    """Multi-hop expansion guided by relation heuristics.

    Aligns with non-parametric multi-stage retrieval approaches surveyed (e.g.,
    BFS/Steiner tree variants) but keeps implementation lightweight.
    """

    seeds = [node for node in seed_nodes if graph.has_node(node)]
    visited: Set[str] = set(seeds)
    scores: Dict[str, float] = {node: 1.0 for node in seeds}

    queue: deque[Tuple[str, int]] = deque((node, 0) for node in seeds)

    while queue and len(visited) < max_nodes:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue

        base_score = scores.get(node, 1.0)
        for neighbor in graph.neighbors(node):
            edge_data = graph.get_edge_data(node, neighbor) or {}
            relation = edge_data.get("relation")
            weight_attr = edge_data.get("weight")
            candidate_score = _score_neighbor(base_score, relation, weight_attr)

            if neighbor not in scores or candidate_score > scores[neighbor]:
                scores[neighbor] = candidate_score

            if neighbor not in visited and len(visited) < max_nodes:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return visited, scores


def process_notes_to_graph(notes):
    graph = nx.Graph()
    patient_node = add_or_get_node(graph, 'patient', label="Patient")
    for i, record in enumerate(notes):
        note_node = add_or_get_node(graph, f'n{i}', label="Note", index=i)
        graph.add_edge(patient_node, note_node, relation="HAS_NOTE")
        resolved_note_date = record['day']
        if resolved_note_date is not None:
            date_node = add_or_get_node(graph, resolved_note_date, label="Date")
            graph.add_edge(note_node, date_node, relation="HAS_DATE")
            graph.nodes[note_node]["note_date"] = resolved_note_date

        note_entities = []
        for alias in record['tags']:
            entity = add_or_get_node(graph, alias, label='Accession')
            graph.add_edge(note_node, entity, relation='MENTIONS')
            note_entities.append(entity)

        for sentence_index, mention in enumerate(record['sentences']):
            sentence_id = f"{note_node}_sent_{sentence_index}"
            sentence = mention['text']
            graph.add_node(
                sentence_id, label="Sentence", text=sentence,
                original_text=sentence, note_id=note_node,
                note_date=resolved_note_date, **{k:v for k,v in mention.items() if k!='text'}
            )
            graph.add_edge(
                note_node, sentence_id, relation="CONTAINS_SENTENCE",
                source_sentence=sentence, source_sentence_id=sentence_id,
                source_sentence_index=sentence_index, source_note_id=note_node,
            )
            entity = add_or_get_node(graph, mention['gene'], label="GeneProtein")
            graph.add_edge(sentence_id, entity, relation="MENTIONS")
            if entity not in note_entities:
                note_entities.append(entity)

        for j in range(len(note_entities)):
            for k in range(j + 1, len(note_entities)):
                ent1, ent2 = note_entities[j], note_entities[k]
                if ent1 != ent2:
                    if graph.has_edge(ent1, ent2):
                        graph[ent1][ent2]["weight"] = (
                            graph[ent1][ent2].get("weight", 1) + 1
                        )
                    else:
                        graph.add_edge(ent1, ent2, relation="CO_OCCURS", weight=1)

    return graph


def retrieve(chart, model):
    """Compile a full case. Row 0 is the signed specimen register."""
    panels, notes = chart['panels'], chart['notes']
    g = process_notes_to_graph(notes)
    k = len(notes) // (1 + len(panels))
    tags = [v for v,d in g.nodes(data=True) if d['label']=='Accession']
    fields = np.array([[g.has_edge(f'n{i}', t) for t in tags] for i in range(len(notes))],
                      dtype=np.float32)
    # Score every report as a possible context for every other report.
    affinity = model.score(fields)
    candidates = {}
    for b, genes in enumerate(panels, 1):
        for gene in genes:
            nodes, strength = structural_expand_subgraph(g, [gene], max_nodes=len(g)+1)
            hits = []
            for node in sorted(nodes, key=str):
                d = g.nodes[node]
                if d['label'] != 'Sentence' or d['gene'] != gene:
                    continue
                note = d['note_id']
                if note in nodes and g.nodes[note]['index'] // k == b:
                    hits.append(dict(d, row=g.nodes[note]['index'] % k,
                                     strength=strength[note]))
            candidates[gene] = sorted(hits, key=lambda m:m['id'])

    def matrix(key):
        return np.array([n[key] for n in notes]).reshape(len(panels)+1, k, -1)
    days = np.array([g.nodes[f'n{i}'].get('note_date', np.nan)
                     for i in range(len(notes))], dtype=float)
    qc = chart.get('qc')
    if qc is None:
        # Neutral controls for the tiny interface example.
        b = len(panels)
        qc = dict(ladder=np.full((b+1,k,12), 7.), reference=np.zeros((b+1,12)),
                  length_bp=np.full((b,2), 150.), recovery=np.zeros((b,2)),
                  bulk=np.full((b,k,2), 7.))
    return dict(qc=qc, panels=panels, depth=matrix('depth'), alt=matrix('alt'),
                purity=matrix('purity')[:,:,0], day=days.reshape(-1,k),
                affinity=affinity, candidates=candidates)
