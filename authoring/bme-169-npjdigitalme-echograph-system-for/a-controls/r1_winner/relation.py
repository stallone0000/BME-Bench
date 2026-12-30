"""Sentence-level relation scorer and report decoder."""
from collections import Counter
from typing import NamedTuple

import numpy as np
import torch
from numba import njit

from rewards import _fact, _fact_weight
from utils import tokenize


class Projection(torch.nn.Module):
    input_dim = 12

    def forward(self, x):
        return torch.tanh(x)


class RelationExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._active_namespace = "findings"
        self._relation_feedforwards = torch.nn.ModuleDict({"findings": Projection()})
        head = torch.nn.Linear(12, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([
                [.18, .36, 0, .12, .1, 0, 0, 0, .68, .8, .32, .5],
                [0, .1, .52, .1, 0, 0, .41, 0, .38, .28, .62, .7],
                [.16, .47, 0, 0, 0, .25, 0, 0, .62, .67, .1, .42],
                [0, 0, .1, .39, 0, 0, .26, .18, .42, .2, .59, .48]
            ], dtype=torch.float64))
        self._relation_scorers = torch.nn.ModuleDict({"findings": head})

    @staticmethod
    def _compute_span_pair_embeddings(top_span_embeddings: torch.FloatTensor):
        # Shape: (batch_size, num_spans_to_keep, num_spans_to_keep, embedding_size)
        num_candidates = top_span_embeddings.size(1)

        embeddings_1_expanded = top_span_embeddings.unsqueeze(2)
        embeddings_1_tiled = embeddings_1_expanded.repeat(1, 1, num_candidates, 1)

        embeddings_2_expanded = top_span_embeddings.unsqueeze(1)
        embeddings_2_tiled = embeddings_2_expanded.repeat(1, num_candidates, 1, 1)

        similarity_embeddings = embeddings_1_expanded * embeddings_2_expanded

        pair_embeddings_list = [embeddings_1_tiled, embeddings_2_tiled, similarity_embeddings]
        pair_embeddings = torch.cat(pair_embeddings_list, dim=3)

        return pair_embeddings

    def _compute_relation_scores(self, pairwise_embeddings, top_span_mention_scores):
        relation_feedforward = self._relation_feedforwards[self._active_namespace]
        relation_scorer = self._relation_scorers[self._active_namespace]

        batch_size = pairwise_embeddings.size(0)
        max_num_spans = pairwise_embeddings.size(1)
        feature_dim = relation_feedforward.input_dim

        embeddings_flat = pairwise_embeddings.view(-1, feature_dim)

        relation_projected_flat = relation_feedforward(embeddings_flat)
        relation_scores_flat = relation_scorer(relation_projected_flat)

        relation_scores = relation_scores_flat.view(batch_size, max_num_spans, max_num_spans, -1)

        # Add the mention scores for each of the candidates.

        relation_scores += (top_span_mention_scores.unsqueeze(-1) +
                            top_span_mention_scores.transpose(1, 2).unsqueeze(-1))

        shape = [relation_scores.size(0), relation_scores.size(1), relation_scores.size(2), 1]
        dummy_scores = relation_scores.new_zeros(*shape)

        relation_scores = torch.cat([dummy_scores, relation_scores], -1)
        return relation_scores

    @torch.no_grad()
    def score(self, embeddings, mentions):
        pair = self._compute_span_pair_embeddings(torch.tensor(embeddings, dtype=torch.float64))
        return self._compute_relation_scores(pair, torch.tensor(mentions, dtype=torch.float64))

    def decode(self, report):
        """Return complete document graphs in the compact form specified in CONTRACT.md."""
        return _decode(report)


def _span(tokens, first, last, label):
    return " ".join(tokens[first:last + 1]).lower(), label


class _ChoiceFeatures(NamedTuple):
    choices: list
    keys: np.ndarray
    duplicate_costs: np.ndarray
    weights: np.ndarray
    probabilities: np.ndarray
    mass_indices: np.ndarray
    representatives: np.ndarray
    representative_for_choice: np.ndarray


class _FieldTargets(NamedTuple):
    mass: int
    matches: np.ndarray
    features: _ChoiceFeatures
    flow: np.ndarray
    mode: np.ndarray
    diversion: np.ndarray


def _sentence_choices(sentence, include_features):
    """Enumerate legal graphs and their conditional masses for all three modes."""
    roots = sentence["roots"]
    reference = tokenize(sentence["reference"])
    hypothesis = tokenize(sentence["text"])
    gold_dependents = [[], []]
    for first, last, label, kind, destination in sentence["gold"]:
        gold_dependents[destination].append((*_span(reference, first, last, label), kind))
    gold = Counter(
        _fact(_span(reference, *root), dependents)
        for root, dependents in zip(roots, gold_dependents)
    )
    mass = sum(_fact_weight(fact) * count for fact, count in gold.items())
    root_spans = [_span(hypothesis, *root) for root in roots]
    groups = sentence["groups"]
    feature_ids = {}
    weights = []

    def feature(key, weight):
        if key not in feature_ids:
            feature_ids[key] = len(weights)
            weights.append(weight)
        return feature_ids[key]

    # Express all squared discrepancies relative to the flow loss ceiling.
    annotation_weight = (0.115 / 0.037) ** 2 / (2 * len(groups))
    fact_weight = 1.25 * (0.115 / 0.1345) ** 2 / mass
    ports = {port: i for i, port in enumerate(dict.fromkeys(sentence["ports"]))}
    alternatives = []
    for group, port, optional in zip(groups, sentence["ports"], sentence["optional"]):
        options = []
        for index, (first, last, label, kind, dest, node, edge) in enumerate(group):
            keys = ()
            if include_features:
                keys = (
                    feature(("span", first, last, label), annotation_weight),
                    feature(("edge", first, last, *roots[dest][:2], kind), annotation_weight),
                )
            options.append((
                index, 1 << (2 * ports[port] + dest), dest,
                (*_span(hypothesis, first, last, label), kind), keys,
                node[0] + edge[0], node[1] + edge[1], node[2] + edge[2],
            ))
        if optional:
            options.append((-1, 0, 0, None, (), 0., 0., 0.))
        alternatives.append(options)

    choices, logits, matches, features, duplicate_costs = [], [], [], [], []
    dependents = [[], []]
    possible_matches = [any(root == fact[0] for fact in gold) for root in root_spans]
    choice = []
    selected_keys = []

    def visit(depth, occupied, logit0, logit1, logit2):
        if depth == len(alternatives):
            left = _fact(root_spans[0], dependents[0]) if include_features or possible_matches[0] else None
            right = _fact(root_spans[1], dependents[1]) if include_features or possible_matches[1] else None
            matched = _fact_weight(left) if left in gold else 0
            if gold.get(right, 0) > (left == right):
                matched += _fact_weight(right)
            matches.append(matched)
            logits.append((logit0, logit1, logit2))
            if include_features:
                left_id = feature(("fact", left), fact_weight * _fact_weight(left))
                right_id = feature(("fact", right), fact_weight * _fact_weight(right))
                features.append((*selected_keys, left_id, right_id))
                duplicate_costs.append(2 * weights[left_id] if left_id == right_id else 0.)
                choices.append(choice.copy())
            return
        for index, port, dest, dependent, keys, a, b, c in alternatives[depth]:
            if occupied & port:
                continue
            choice.append(index)
            if port:
                dependents[dest].append(dependent)
                selected_keys.extend(keys)
            visit(depth + 1, occupied | port, logit0 + a, logit1 + b, logit2 + c)
            if port:
                dependents[dest].pop()
                if keys:
                    del selected_keys[-len(keys):]
            choice.pop()

    visit(0, 0, 0., 0., 0.)
    logits = np.array(logits)
    probabilities = np.exp(logits - logits.max(axis=0))
    probabilities /= probabilities.sum(axis=0)
    values, indices = np.unique(matches, return_inverse=True)
    mode_mass = np.zeros((len(values), 3))
    np.add.at(mode_mass, indices, probabilities)
    details = None
    if include_features:
        # Equivalent graphs can share a representative in the submitted ensemble.
        # Their probabilities still contribute separately to the target.
        representatives = {}
        width = 2 * len(groups) + 2
        padded = np.full((len(choices), width), len(weights), dtype=np.int32)
        mapping = np.empty(len(features), dtype=np.int32)
        for i, keys in enumerate(features):
            padded[i, :len(keys)] = keys
            mapping[i] = representatives.setdefault(tuple(sorted(keys)), i)
        details = _ChoiceFeatures(
            choices, padded, np.array(duplicate_costs), np.array([*weights, 0.]),
            probabilities, indices.astype(np.int32),
            np.array(list(representatives.values()), dtype=np.int32), mapping,
        )
    return mass, values, mode_mass, details


def _mode_transition(batch, field, stream_start):
    if field:
        base = np.asarray(batch["links"][field - 1])
    else:
        base = np.asarray(batch["initial"])
        if not stream_start:
            base = base + np.asarray(batch["bridge"])
    logits = (
        base
        + (np.arange(6)[:, None, None, None] / 5) * np.asarray(batch["pressure"])
        + (np.arange(4)[None, :, None, None] / 3) * np.asarray(batch["escalation"])
    )
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return np.broadcast_to(weights / weights.sum(axis=-1, keepdims=True), (6, 4, 3, 3))


def _work(mass, matches):
    return 2 * ((mass - matches) // 10) + (mass - matches) % 10


def _advance(diverted, scores, transition, service, mass, matches, mode_mass):
    """Propagate two marginals with common (queue, duration, mode) coordinates."""
    new_diverted = np.zeros((6, 4, 3, diverted.shape[-1] + 4))
    new_scores = np.zeros((6, 4, 3, scores.shape[-1] + mass))
    flow = np.zeros((6, 4, len(matches)))
    mode = np.zeros(3)
    for queue, duration in np.argwhere(diverted.any(axis=(2, 3))):
        transfer = transition[queue, duration].T
        by_diversion = transfer @ diverted[queue, duration]
        by_score = transfer @ scores[queue, duration]
        by_mode = by_diversion.sum(axis=1)
        mode += by_mode
        flow[queue, duration] = mode_mass @ by_mode
        for index, (matched, work) in enumerate(zip(matches, _work(mass, matches))):
            pending = max(0, queue - service) + work
            overflow = max(0, pending - 5)
            next_queue = pending - overflow
            next_duration = 3 if overflow else max(0, duration - 1)
            probability = mode_mass[index, :, None]
            new_diverted[next_queue, next_duration, :, overflow:overflow + diverted.shape[-1]] += (
                by_diversion * probability
            )
            new_scores[next_queue, next_duration, :, matched:matched + scores.shape[-1]] += (
                by_score * probability
            )
    return new_diverted, new_scores, flow, mode


def _decode(report):
    # Neither target marginal is conditioned on the submitted ledger.
    diverted = np.zeros((6, 4, 3, 1))
    diverted[0, 0, 0, 0] = 1.
    scores = diverted.copy()
    fields = []
    batches = [*report["history"], report]
    for batch_index, batch in enumerate(batches):
        current = batch_index == len(batches) - 1
        for i, (sentence, service) in enumerate(zip(batch["sentences"], batch["service"])):
            mass, matches, mode_mass, details = _sentence_choices(sentence, current)
            transition = _mode_transition(batch, i, batch_index == 0)
            diverted, scores, flow, mode = _advance(
                diverted, scores, transition, service, mass, matches, mode_mass,
            )
            if current:
                fields.append(_FieldTargets(mass, matches, details, flow, mode, diverted.sum(axis=(1, 2))))

    state = diverted.sum(axis=2)
    score_by_duration = scores.sum(axis=(0, 2))
    escalation = np.cumsum(np.stack((score_by_duration[0], score_by_duration[1:].sum(axis=0))), axis=1)
    prefix = escalation.sum(axis=0)[:-1]
    return _fit_ensemble(fields, report["service"], report["ledger"], state, prefix, escalation)


def _ensemble_candidates(keys, indices, reps, mapping, probabilities):
    """Keep a bounded search set for each mass, covering its common features."""
    if len(reps) <= 384:
        return reps
    likelihood = np.bincount(mapping, weights=probabilities, minlength=len(keys))
    rng = np.random.default_rng(24371)
    candidates = []
    for mass in np.unique(indices):
        same_mass = reps[indices[reps] == mass]
        rank = same_mass[np.argsort(-likelihood[same_mass], kind="stable")]
        preferred = rank
        if len(rank) > 384:
            # Retain ways to combine individually plausible features that may
            # be absent from the most likely complete graphs.
            remainder = rank[160:]
            priorities = rng.exponential(size=len(remainder)) / np.sqrt(likelihood[remainder])
            diverse = remainder[np.argpartition(priorities, 223)[:224]]
            features = keys[rank].ravel()
            feature_mass = np.bincount(
                features, weights=np.repeat(likelihood[rank], keys.shape[1]),
            )
            unique, first = np.unique(features, return_index=True)
            common = feature_mass[unique] >= 0.025 * likelihood[rank].sum()
            champions = rank[first[common] // keys.shape[1]]
            preferred = np.unique(np.concatenate((rank[:160], diverse, champions)))
        candidates.extend(preferred)
    return np.asarray(candidates, dtype=np.int32)


def _fit_ensemble(fields, service, ledger, state, prefix, escalation):
    if all(len(field.features.representatives) == 1 for field in fields):
        forced = [field.features.choices[field.features.representatives[0]] for field in fields]
        return [[choices.copy() for choices in forced] for _ in ledger]

    targets = [0.]
    weights = [0.]

    def register(target, weight):
        start = len(targets)
        targets.extend(np.ravel(target))
        weights.extend(np.broadcast_to(weight, np.shape(target)).ravel())
        return start

    ledger = np.asarray(ledger, dtype=np.int32)
    matches_by_field = []
    work_by_field = []
    events = []
    choice_sets = []
    graph_keys = []
    graph_costs = []
    graph_mass = []
    graph_bounds = [0]
    width = max(field.features.keys.shape[1] for field in fields)
    for i, (mass, matches, details, flow, mode, diversion) in enumerate(fields):
        choices, keys, costs, key_weights, probabilities, indices, reps, mapping = details
        marginal = probabilities @ mode
        reps = _ensemble_candidates(keys, indices, reps, mapping, marginal)
        choice_sets.append([choices[rep] for rep in reps])
        matches_by_field.append(matches)
        work_by_field.append(_work(mass, matches))
        target = np.bincount(
            keys.ravel(), weights=np.repeat(marginal, keys.shape[1]),
            minlength=len(key_weights),
        )
        target[-1] = 0.
        offset = register(target, key_weights)
        padded = np.zeros((len(reps), width), dtype=np.int32)
        padded[:, :keys.shape[1]] = keys[reps] + offset
        graph_keys.append(padded)
        graph_costs.extend(costs[reps])
        graph_mass.extend(indices[reps])
        graph_bounds.append(graph_bounds[-1] + len(reps))

        diversion_width = max(diversion.shape[1], int(ledger[:, 2].max()) + 4 * (i + 1) + 1)
        diversion = np.pad(diversion, ((0, 0), (0, diversion_width - diversion.shape[1])))
        events.append((
            register(flow, 1.),
            register(diversion, (0.115 / 0.1375) ** 2),
            diversion_width,
            len(matches),
        ))
    # Keep the end-of-batch review states representative for the next call.
    boundary_offset = register(state.sum(axis=2), 0.35)
    boundary_width = max(state.shape[2], int(ledger[:, 2].max()) + 4 * len(fields) + 1)
    state = np.pad(state, ((0, 0), (0, 0), (0, boundary_width - state.shape[2])))
    joint_offset = register(state, 0.18)
    sizes = np.array([len(m) for m in matches_by_field], dtype=np.int32)
    strides = np.cumprod(sizes, dtype=np.int32) // sizes
    digits = (np.arange(int(np.prod(sizes)))[:, None] // strides % sizes).astype(np.int32)
    matched = np.stack([values[digits[:, i]] for i, values in enumerate(matches_by_field)], axis=1)
    work = np.stack([values[digits[:, i]] for i, values in enumerate(work_by_field)], axis=1)
    path_keys, path_scores, path_escalates = _path_events(
        ledger, np.asarray(service), matched, work, digits, np.asarray(events),
        boundary_offset, joint_offset, boundary_width,
    )

    # A point score contributes to the tail of the prefix CDF and to one of
    # the two disjoint escalation CDFs. Keep them in ensemble-count units.
    cdf_target = np.vstack((np.pad(prefix, (0, 1)), escalation)) * 16
    resolution = np.abs(cdf_target - np.rint(cdf_target))
    cdf_scale = np.array([
        29. / (0.008 * len(prefix) + resolution[0].sum()),
        32. / (0.008 * escalation.size + resolution[1:].sum()),
    ])
    selected = _optimize(
        -16 * np.array(targets), np.array(weights), -cdf_target, cdf_scale,
        np.concatenate(graph_keys), np.array(graph_costs), np.array(graph_mass),
        np.array(graph_bounds), sizes, strides, digits, path_keys, path_scores, path_escalates,
    )
    return [
        [choice_sets[i][int(option - graph_bounds[i])].copy() for i, option in enumerate(row)]
        for row in selected
    ]


@njit
def _path_events(ledger, service, matched, work, digits, events, boundary_offset, joint_offset, boundary_width):
    paths, fields = work.shape
    keys = np.empty((16, paths, 2 * fields + 2), dtype=np.int32)
    scores = np.empty((16, paths), dtype=np.int32)
    escalates = np.empty((16, paths), dtype=np.int32)
    for row in range(16):
        for path in range(paths):
            queue, duration, diverted, score = ledger[row]
            for i in range(fields):
                flow, diversion, diversion_width, mass_count = events[i]
                keys[row, path, 2 * i] = flow + (queue * 4 + duration) * mass_count + digits[path, i]
                pending = max(0, queue - service[i]) + work[path, i]
                overflow = max(0, pending - 5)
                queue = pending - overflow
                duration = 3 if overflow else max(0, duration - 1)
                diverted += overflow
                score += matched[path, i]
                keys[row, path, 2 * i + 1] = diversion + queue * diversion_width + diverted
            end_state = queue * 4 + duration
            keys[row, path, -2] = boundary_offset + end_state
            keys[row, path, -1] = joint_offset + end_state * boundary_width + diverted
            scores[row, path] = score
            escalates[row, path] = 1 + (duration > 0)
    return keys, scores, escalates


@njit
def _add_path(residual, cdf, keys, score, escalates, delta):
    for key in keys:
        residual[key] += delta
    for k in range(score, cdf.shape[1] - 1):
        cdf[0, k] += delta
    for k in range(score, cdf.shape[1]):
        cdf[escalates, k] += delta


@njit
def _add_graphs(residual, keys, options, delta):
    for option in options:
        for key in keys[option]:
            residual[key] += delta


@njit
def _cdf_costs(cdf, scale, addition, overlap):
    for axis in range(3):
        one = 0.
        two = 0.
        end = cdf.shape[1] - (axis == 0)
        addition[axis, end:] = 0.
        overlap[axis, end:] = 0.
        for k in range(end - 1, -1, -1):
            value = cdf[axis, k]
            delta = abs(value + 1.) - abs(value)
            one += delta
            two += abs(value + 2.) - abs(value + 1.) - delta
            addition[axis, k] = one * scale[int(axis != 0)]
            overlap[axis, k] = two * scale[int(axis != 0)]


@njit
def _path_cost(increments, addition, keys, score, escalates):
    cost = addition[0, score] + addition[escalates, score]
    for key in keys:
        cost += increments[key]
    return cost


@njit
def _choose_row(
    row, residual, weights, cdf, cdf_scale, addition, overlap, paths, graphs,
    graph_keys, graph_costs, graph_mass, graph_bounds, sizes, digits,
    path_keys, path_scores, path_escalates, jitter,
):
    old = paths[row]
    if old >= 0:
        _add_path(residual, cdf, path_keys[row, old], path_scores[row, old], path_escalates[row, old], -1.)
        _add_graphs(residual, graph_keys, graphs[row], -1.)
    increments = (2. * residual + 1.) * weights
    _cdf_costs(cdf, cdf_scale, addition, overlap)
    best_graphs = np.full((len(sizes), 4), -1, dtype=np.int32)
    best_costs = np.full((len(sizes), 4), np.inf)
    for i in range(len(sizes)):
        if old >= 0:
            option = graphs[row, i]
            mass = graph_mass[option]
            cost = graph_costs[option]
            for key in graph_keys[option]:
                cost += increments[key]
            best_graphs[i, mass] = option
            best_costs[i, mass] = cost
        for option in range(graph_bounds[i], graph_bounds[i + 1]):
            cost = graph_costs[option]
            for key in graph_keys[option]:
                cost += increments[key]
            mass = graph_mass[option]
            if cost < best_costs[i, mass] - 1e-10:
                best_costs[i, mass] = cost
                best_graphs[i, mass] = option

    best = max(0, old)
    best_value = np.inf
    for step in range(len(digits)):
        # Evaluate the incumbent first to preserve consistent ties.
        path = (step + max(0, old)) % len(digits)
        value = _path_cost(
            increments, addition, path_keys[row, path], path_scores[row, path], path_escalates[row, path],
        )
        for i in range(len(sizes)):
            value += best_costs[i, digits[path, i]]
        if jitter:
            value += jitter * np.random.random()
        if value < best_value - 1e-10:
            best, best_value = path, value
    changed = old != best
    paths[row] = best
    for i in range(len(sizes)):
        option = best_graphs[i, digits[best, i]]
        changed = changed or graphs[row, i] != option
        graphs[row, i] = option
    _add_path(residual, cdf, path_keys[row, best], path_scores[row, best], path_escalates[row, best], 1.)
    _add_graphs(residual, graph_keys, graphs[row], 1.)
    return changed


@njit
def _pair_cost(weights, residual, addition, overlap, keys_a, keys_b, score_a, score_b, flag_a, flag_b):
    value = addition[0, score_a] + addition[flag_a, score_a]
    value += addition[0, score_b] + addition[flag_b, score_b]
    for i in range(len(keys_a)):
        # The feature space is disjoint between field and event types.
        a, b = keys_a[i], keys_b[i]
        value += (2. * residual[a] + 1.) * weights[a]
        value += (2. * residual[b] + 1.) * weights[b]
        if a == b:
            value += 2. * weights[a]
    upper_score = max(score_a, score_b)
    value += overlap[0, upper_score]
    if flag_a == flag_b:
        value += overlap[flag_a, upper_score]
    return value


@njit
def _swap_pass(
    residual, weights, cdf, cdf_scale, addition, overlap, paths, graphs,
    digits, strides, path_keys, scores, flags,
):
    """Exchange arbitrary subsets of two rows' fields while keeping their ledgers."""
    moved = False
    order = np.random.permutation(16)
    for pos, row_a in enumerate(order):
        for row_b in order[:pos]:
            a, b = paths[row_a], paths[row_b]
            if a == b:
                continue
            deltas = (digits[b] - digits[a]) * strides
            active = np.nonzero(deltas)[0]
            _add_path(residual, cdf, path_keys[row_a, a], scores[row_a, a], flags[row_a, a], -1.)
            _add_path(residual, cdf, path_keys[row_b, b], scores[row_b, b], flags[row_b, b], -1.)
            _cdf_costs(cdf, cdf_scale, addition, overlap)
            best = _pair_cost(
                weights, residual, addition, overlap, path_keys[row_a, a], path_keys[row_b, b],
                scores[row_a, a], scores[row_b, b], flags[row_a, a], flags[row_b, b],
            )
            mask = 0
            next_a, next_b = a, b
            for candidate in range(1, 1 << len(active)):
                delta = 0
                for j, field in enumerate(active):
                    if candidate & (1 << j):
                        delta += deltas[field]
                pa, pb = a + delta, b - delta
                value = _pair_cost(
                    weights, residual, addition, overlap, path_keys[row_a, pa], path_keys[row_b, pb],
                    scores[row_a, pa], scores[row_b, pb], flags[row_a, pa], flags[row_b, pb],
                )
                if value < best - 1e-10:
                    best, mask = value, candidate
                    next_a, next_b = pa, pb
            if mask:
                moved = True
                paths[row_a], paths[row_b] = next_a, next_b
                for j, field in enumerate(active):
                    if mask & (1 << j):
                        graphs[row_a, field], graphs[row_b, field] = graphs[row_b, field], graphs[row_a, field]
            _add_path(residual, cdf, path_keys[row_a, next_a], scores[row_a, next_a], flags[row_a, next_a], 1.)
            _add_path(residual, cdf, path_keys[row_b, next_b], scores[row_b, next_b], flags[row_b, next_b], 1.)
    return moved


@njit
def _objective(residual, weights, cdf, scale):
    return (
        np.sum(weights * residual ** 2)
        + scale[0] * np.sum(np.abs(cdf[0, :-1]))
        + scale[1] * np.sum(np.abs(cdf[1:]))
    )


@njit
def _optimize(
    target, weights, cdf_target, cdf_scale, graph_keys, graph_costs, graph_mass,
    graph_bounds, sizes, strides, digits, path_keys, path_scores, path_escalates,
):
    """Search row replacements and exchanges from deterministic restarts."""
    np.random.seed(90317)
    residual = target.copy()
    cdf = cdf_target.copy()
    addition = np.empty_like(cdf)
    overlap = np.empty_like(cdf)
    paths = np.full(16, -1, dtype=np.int32)
    graphs = np.full((16, len(sizes)), -1, dtype=np.int32)
    best_paths = paths.copy()
    best_graphs = graphs.copy()
    best_residual = residual.copy()
    best_cdf = cdf.copy()
    best = np.inf
    restarts = 7 if len(graph_keys) > 1600 else 11
    for restart in range(restarts):
        order = np.random.permutation(16)
        if restart in (0, 4, 8):
            paths[:] = -1
            residual[:] = target
            cdf[:] = cdf_target
        elif restart:
            paths[:] = best_paths
            graphs[:] = best_graphs
            residual[:] = best_residual
            cdf[:] = best_cdf
            for row in order[:2 + restart % 4]:
                path = paths[row]
                _add_path(residual, cdf, path_keys[row, path], path_scores[row, path], path_escalates[row, path], -1.)
                _add_graphs(residual, graph_keys, graphs[row], -1.)
                paths[row] = -1
        for sweep in range(8):
            changed = False
            for row in order:
                changed |= _choose_row(
                    row, residual, weights, cdf, cdf_scale, addition, overlap, paths, graphs,
                    graph_keys, graph_costs, graph_mass, graph_bounds, sizes, digits,
                    path_keys, path_scores, path_escalates, (1.2 + restart % 4) if restart and not sweep else 0.,
                )
            swapped = _swap_pass(
                residual, weights, cdf, cdf_scale, addition, overlap, paths, graphs,
                digits, strides, path_keys, path_scores, path_escalates,
            )
            if not changed and not swapped:
                break
            order = np.random.permutation(16)
        value = _objective(residual, weights, cdf, cdf_scale)
        if value < best - 1e-9:
            best = value
            best_paths[:] = paths
            best_graphs[:] = graphs
            best_residual[:] = residual
            best_cdf[:] = cdf
    return best_graphs
