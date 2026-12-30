"""Exact posterior statistics and finite-ensemble selection for an audit packet."""
from collections import Counter
from itertools import product

import numpy as np
from numba import njit

from rewards import _fact, _fact_mass, _fact_weight
from utils import tokenize


_REPLICAS = 16
_LIMITS = np.array([0.000930, 0.001525, 0.01062, 0.00597, 1.105])


class _Sentence:
    def __init__(self, sentence):
        roots = sentence["roots"]
        words = tokenize(sentence["text"])
        reference = tokenize(sentence["reference"])
        hypothesis_roots = [self._mention(words, *root) for root in roots]
        reference_roots = [self._mention(reference, *root) for root in roots]
        reference_children = [[], []]
        for first, last, label, kind, dest in sentence["gold"]:
            reference_children[dest].append((*self._mention(reference, first, last, label), kind))
        gold = Counter(_fact(root, children) for root, children in zip(reference_roots, reference_children))
        self.mass = _fact_mass(gold)

        groups = sentence["groups"]
        self.group_count = len(groups)
        self.choices = []
        scores, log_weights, self.features = [], [], []
        graph_ids, graph_index = {}, []
        self.feature_ids = {}
        dimensions = [
            list(range(len(group))) + ([-1] if optional else [])
            for group, optional in zip(groups, sentence["optional"])
        ]
        alternatives = []
        for group, port in zip(groups, sentence["ports"]):
            options = []
            for first, last, label, kind, dest, node, edge in group:
                anchor = roots[dest]
                span = self._feature(0, (first, last, label), 1 / self.group_count)
                relation = self._feature(1, (first, last, *anchor[:2], kind), 1 / self.group_count)
                dependent = (*self._mention(words, first, last, label), kind)
                potential = tuple(a + b for a, b in zip(node, edge))
                options.append(((port, dest), span, relation, dependent, potential))
            alternatives.append(options)

        for choices in product(*dimensions):
            options = [group[index] for group, index in zip(alternatives, choices) if index >= 0]
            if len({option[0] for option in options}) != len(options):
                continue
            children = [[], []]
            features = []
            weight = [0., 0., 0.]
            for (_, dest), span, relation, dependent, potential in options:
                features.extend((span, relation))
                children[dest].append(dependent)
                for mode in range(3):
                    weight[mode] += potential[mode]
            facts = Counter(_fact(root, deps) for root, deps in zip(hypothesis_roots, children))
            for fact, count in facts.items():
                features.extend([self._feature(2, fact, _fact_weight(fact) / self.mass)] * count)
            signature = tuple(sorted(Counter(features).items()))
            index = graph_ids.setdefault(signature, len(self.choices))
            if index == len(self.choices):
                self.choices.append(choices)
                self.features.append(signature)
                scores.append(_fact_mass(facts & gold))
            graph_index.append(index)
            log_weights.append(weight)

        self.scores, self.states = np.unique(scores, return_inverse=True)
        log_weights = np.asarray(log_weights)
        # Each offset is common to all graphs and modes in this sentence.
        weights = np.zeros((len(self.choices), 3))
        np.add.at(weights, graph_index, np.exp(log_weights - log_weights.max()))
        self.emission = weights.sum(axis=0)
        self.graph_given_mode = weights / self.emission
        self.score_given_mode = np.stack([
            self.graph_given_mode[self.states == s].sum(axis=0) for s in range(len(self.scores))
        ], axis=1)

    @staticmethod
    def _mention(words, first, last, label):
        return " ".join(words[first:last + 1]).lower(), label

    def _feature(self, category, key, scale):
        return self.feature_ids.setdefault((category, key), (len(self.feature_ids), scale, category))[0]


def _posterior(report, sentences):
    emission = np.stack([sentence.emission for sentence in sentences])
    links = np.asarray(report["links"], dtype=float)
    transfer = np.exp(links - links.max(axis=(1, 2), keepdims=True)) * emission[1:, None, :]
    backward = np.ones_like(emission)
    transitions = np.empty_like(transfer)
    for i in range(len(transfer) - 1, -1, -1):
        weighted = transfer[i] * backward[i + 1]
        sums = weighted.sum(axis=1)
        backward[i] = sums / sums.max()
        transitions[i] = weighted / sums[:, None]
    initial = np.asarray(report["initial"], dtype=float)
    first = np.exp(initial - initial.max()) * emission[0] * backward[0]
    modes = np.empty_like(emission)
    modes[0] = first / first.sum()
    for i, transition in enumerate(transitions):
        modes[i + 1] = modes[i] @ transition
    return modes, transitions


def _score_distribution(sentences, first_mode, transitions, total):
    count = len(sentences)
    suffix = np.zeros((count, 3, total + 1))
    after = np.zeros_like(suffix)
    after[-1, :, 0] = 1
    for i in range(count - 1, -1, -1):
        if i + 1 < count:
            after[i] = transitions[i] @ suffix[i + 1]
        sentence = sentences[i]
        for state, score in enumerate(sentence.scores):
            suffix[i, :, score:] += sentence.score_given_mode[:, state, None] * after[i, :, :total + 1 - score]
    cdf = np.cumsum(first_mode @ suffix[0])
    # Remove accumulated floating-point normalization error at the endpoints.
    cdf = np.clip(cdf / cdf[-1], 0., 1.)
    return suffix, after, cdf


def _draw(probabilities, rng):
    cdf = np.cumsum(probabilities)
    return int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))


def _initial_ensemble(sentences, modes, transitions, suffix, after, cdf, offsets, rng):
    quantiles = (np.arange(_REPLICAS) + 0.5) / _REPLICAS
    totals = np.searchsorted(cdf, quantiles)
    rows = np.empty((_REPLICAS, len(sentences)), dtype=np.int64)
    for row, total in enumerate(totals):
        mode_prior = modes[0]
        for i, sentence in enumerate(sentences):
            mode = _draw(mode_prior * suffix[i, :, total], rng)
            remaining = total - sentence.scores
            state_probability = sentence.score_given_mode[mode] * after[i, mode, np.maximum(remaining, 0)]
            state_probability[remaining < 0] = 0
            state = _draw(state_probability, rng)
            candidates = np.flatnonzero(sentence.states == state)
            graph = candidates[_draw(sentence.graph_given_mode[candidates, mode], rng)]
            rows[row, i] = offsets[i] + graph
            total -= sentence.scores[state]
            if i < len(transitions):
                mode_prior = transitions[i, mode]
    return rows


def _pack_features(sentences, modes):
    offsets = np.cumsum([0] + [len(sentence.choices) for sentence in sentences])
    graph_count = offsets[-1]
    width = max(len(features) for sentence in sentences for features in sentence.features)
    ids = np.zeros((graph_count, width), dtype=np.int64)
    counts = np.zeros_like(ids)
    lengths = np.zeros(graph_count, dtype=np.int64)
    states = np.empty(graph_count, dtype=np.int64)
    targets, scales, categories = [], [], []
    for i, sentence in enumerate(sentences):
        prior = sentence.graph_given_mode @ modes[i]
        feature_count = len(sentence.feature_ids)
        target = np.zeros(feature_count)
        for local_index, features in enumerate(sentence.features):
            graph = offsets[i] + local_index
            lengths[graph] = len(features)
            states[graph] = sentence.states[local_index]
            for slot, (key, count) in enumerate(features):
                ids[graph, slot] = len(targets) + key
                counts[graph, slot] = count
                target[key] += prior[local_index] * count
        targets.extend(target * _REPLICAS)
        for _, scale, category in sentence.feature_ids.values():
            scales.append(scale)
            categories.append(category)
    return offsets, states, ids, counts, lengths, np.array(targets), np.array(scales), np.array(categories)


@njit
def _update_features(graph, sign, residual, ids, counts, lengths):
    for k in range(lengths[graph]):
        residual[ids[graph, k]] += sign * counts[graph, k]


@njit
def _graph_cost(graph, residual, weights, ids, counts, lengths):
    cost = 0.
    for k in range(lengths[graph]):
        key = ids[graph, k]
        count = counts[graph, k]
        cost += weights[key] * count * (2 * residual[key] + count)
    return cost


@njit
def _balanced_start(offsets, states, ids, counts, lengths, targets, weights,
                    score_targets, feature_offsets, row_orders, score_weight):
    """Round sentence marginals before linking rows across the packet."""
    n = len(offsets) - 1
    rows = np.empty((_REPLICAS, n), np.int64)
    feature_counts = np.zeros(len(targets))
    for i in range(n):
        state_residual = np.zeros(score_targets.shape[1])
        for row in row_orders[i]:
            state_residual -= score_targets[i] / _REPLICAS
            for feature in range(feature_offsets[i], feature_offsets[i + 1]):
                feature_counts[feature] -= targets[feature] / _REPLICAS
            lowest = np.inf
            best_graph = offsets[i]
            for graph in range(offsets[i], offsets[i + 1]):
                state = states[graph]
                cost = score_weight * (2 * state_residual[state] + 1)
                cost += _graph_cost(graph, feature_counts, weights, ids, counts, lengths)
                if cost < lowest - 1e-12:
                    lowest, best_graph = cost, graph
            rows[row, i] = best_graph
            state_residual[states[best_graph]] += 1
            _update_features(best_graph, 1, feature_counts, ids, counts, lengths)
    return rows


@njit
def _packet_steps(totals, first, second, cdf):
    """Cost of adding the first and second rows to the CDF of the other rows."""
    size = len(cdf)
    histogram = np.zeros(size + 1, np.int64)
    for row in range(len(totals)):
        if row != first and row != second:
            histogram[totals[row]] += 1
    steps = np.zeros((2, size + 1))
    count = 0
    for score in range(size):
        count += histogram[score]
        diff = count - cdf[score]
        steps[0, score + 1] = steps[0, score] + abs(diff + 1) - abs(diff)
        steps[1, score + 1] = steps[1, score] + abs(diff + 2) - abs(diff + 1)
    return steps


@njit
def _best_row(row, rows, totals, residual, pairs, offsets, states, ids, counts, lengths,
              scores, state_counts, weights, adjacent_weight, packet_weight, cdf,
              cost, predecessor, best_graph):
    # With the other rows fixed, the incremental cost is additive over
    # sentence graphs, adjacent scores, and the terminal packet total.
    n = rows.shape[1]
    total_range = len(cdf) + 1
    for i in range(n):
        graph = rows[row, i]
        _update_features(graph, -1, residual, ids, counts, lengths)
        if i > 0:
            pairs[i - 1, states[rows[row, i - 1]], states[graph]] -= 1
    cost.fill(np.inf)
    for i in range(n):
        local_cost = np.full(scores.shape[1], np.inf)
        old_graph = rows[row, i]
        # Prefer retaining the old graph when its observable cost is tied.
        old_state = states[old_graph]
        local_cost[old_state] = _graph_cost(old_graph, residual, weights, ids, counts, lengths)
        best_graph[i, old_state] = old_graph
        for graph in range(offsets[i], offsets[i + 1]):
            state = states[graph]
            value = _graph_cost(graph, residual, weights, ids, counts, lengths)
            if value < local_cost[state] - 1e-12:
                local_cost[state] = value
                best_graph[i, state] = graph
        for state in range(state_counts[i]):
            score = scores[i, state]
            if i == 0:
                cost[i, state, score] = local_cost[state]
                continue
            for prev in range(state_counts[i - 1]):
                extra = local_cost[state] + adjacent_weight * (2 * pairs[i - 1, prev, state] + 1)
                for previous_total in range(total_range - score):
                    total = previous_total + score
                    value = cost[i - 1, prev, previous_total] + extra
                    if value < cost[i, state, total] - 1e-12:
                        cost[i, state, total] = value
                        predecessor[i, state, total] = prev

    steps = _packet_steps(totals, row, -1, cdf)
    old_cost = -packet_weight * steps[0, totals[row]]
    for i in range(n):
        graph = rows[row, i]
        old_cost += _graph_cost(graph, residual, weights, ids, counts, lengths)
        if i > 0:
            old_cost += adjacent_weight * (2 * pairs[i - 1, states[rows[row, i - 1]], states[graph]] + 1)
    best_cost = old_cost
    end_state, end_total = -1, -1
    for state in range(state_counts[-1]):
        for total in range(total_range):
            value = cost[n - 1, state, total] - packet_weight * steps[0, total]
            if value < best_cost - 1e-10:
                best_cost, end_state, end_total = value, state, total
    if end_state >= 0:
        totals[row] = end_total
        for i in range(n - 1, -1, -1):
            rows[row, i] = best_graph[i, end_state]
            if i > 0:
                prev = predecessor[i, end_state, end_total]
                end_total -= scores[i, end_state]
                end_state = prev
    for i in range(n):
        graph = rows[row, i]
        _update_features(graph, 1, residual, ids, counts, lengths)
        if i > 0:
            pairs[i - 1, states[rows[row, i - 1]], states[graph]] += 1
    return end_state >= 0


@njit
def _pair_add_cost(pairs, i, a, b, c, d):
    value = 2 * (pairs[i, a, b] + pairs[i, c, d]) + 2
    if a == c and b == d:
        value += 2
    return value


@njit
def _swap_rows(first, second, rows, totals, pairs, states, scores, adjacent_weight,
               packet_weight, cdf, cost, predecessor, row_states):
    # A chain DP chooses which sentences to exchange between the two rows.
    n = rows.shape[1]
    for i in range(n):
        row_states[i, 0] = states[rows[first, i]]
        row_states[i, 1] = states[rows[second, i]]
    if np.all(row_states[:, 0] == row_states[:, 1]):
        return False
    for i in range(n - 1):
        pairs[i, row_states[i, 0], row_states[i + 1, 0]] -= 1
        pairs[i, row_states[i, 1], row_states[i + 1, 1]] -= 1
    combined = totals[first] + totals[second]
    steps = _packet_steps(totals, first, second, cdf)

    cost.fill(np.inf)
    old_cost = 0.
    combined_prefix = 0
    for i in range(n):
        a, b = row_states[i]
        combined_prefix += scores[i, a] + scores[i, b]
        smallest = max(0, combined_prefix - len(cdf))
        largest = min(len(cdf), combined_prefix)
        for swap in range(2):
            x, y = row_states[i, swap], row_states[i, 1 - swap]
            score = scores[i, x]
            if i == 0:
                cost[i, swap, score] = 0.
                continue
            for last_swap in range(2):
                prev_x, prev_y = row_states[i - 1, last_swap], row_states[i - 1, 1 - last_swap]
                extra = adjacent_weight * _pair_add_cost(pairs, i - 1, prev_x, x, prev_y, y)
                if swap == 0 and last_swap == 0:
                    old_cost += extra
                for total in range(max(score, smallest), largest + 1):
                    value = cost[i - 1, last_swap, total - score] + extra
                    if value < cost[i, swap, total] - 1e-12:
                        cost[i, swap, total] = value
                        predecessor[i, swap, total] = last_swap
    old_cost -= packet_weight * (steps[0, min(totals[first], totals[second])] +
                                 steps[1, max(totals[first], totals[second])])
    best_cost = old_cost
    end_swap, end_total = -1, -1
    for swap in range(2):
        for total in range(max(0, combined - len(cdf)), min(combined, len(cdf)) + 1):
            other = combined - total
            value = cost[n - 1, swap, total] - packet_weight * (steps[0, min(total, other)] +
                                                               steps[1, max(total, other)])
            if value < best_cost - 1e-10:
                best_cost, end_swap, end_total = value, swap, total
    changed = end_swap >= 0
    if changed:
        totals[first], totals[second] = end_total, combined - end_total
        for i in range(n - 1, -1, -1):
            if end_swap:
                rows[first, i], rows[second, i] = rows[second, i], rows[first, i]
            if i > 0:
                prev = predecessor[i, end_swap, end_total]
                end_total -= scores[i, row_states[i, end_swap]]
                end_swap = prev
    for i in range(n - 1):
        pairs[i, states[rows[first, i]], states[rows[first, i + 1]]] += 1
        pairs[i, states[rows[second, i]], states[rows[second, i + 1]]] += 1
    return changed


@njit
def _overlap(first, second, weights, ids, counts, lengths):
    """Weighted inner product of two sorted sparse feature vectors."""
    a, b = 0, 0
    value = 0.
    while a < lengths[first] and b < lengths[second]:
        left = ids[first, a]
        right = ids[second, b]
        if left < right:
            a += 1
        elif left > right:
            b += 1
        else:
            value += weights[left] * counts[first, a] * counts[second, b]
            a += 1
            b += 1
    return value


@njit
def _refine_pair(i, first, second, rows, totals, residual, pairs, offsets, states,
                 ids, counts, lengths, scores, state_counts, weights, adjacent_weight,
                 packet_weight, cdf):
    """Replace two graphs at one sentence jointly, using a shortlist per score."""
    n = rows.shape[1]
    old_first, old_second = rows[first, i], rows[second, i]
    old_a, old_b = states[old_first], states[old_second]
    _update_features(old_first, -1, residual, ids, counts, lengths)
    _update_features(old_second, -1, residual, ids, counts, lengths)
    if i > 0:
        prev_a, prev_b = states[rows[first, i - 1]], states[rows[second, i - 1]]
        pairs[i - 1, prev_a, old_a] -= 1
        pairs[i - 1, prev_b, old_b] -= 1
    if i + 1 < n:
        next_a, next_b = states[rows[first, i + 1]], states[rows[second, i + 1]]
        pairs[i, old_a, next_a] -= 1
        pairs[i, old_b, next_b] -= 1

    width = state_counts[i]
    limit = 16
    values = np.full((width, limit), np.inf)
    graphs = np.zeros((width, limit), np.int64)
    for graph in range(offsets[i], offsets[i + 1]):
        state = states[graph]
        value = _graph_cost(graph, residual, weights, ids, counts, lengths)
        slot = limit - 1
        if value >= values[state, slot]:
            continue
        while slot > 0 and value < values[state, slot - 1]:
            values[state, slot] = values[state, slot - 1]
            graphs[state, slot] = graphs[state, slot - 1]
            slot -= 1
        values[state, slot] = value
        graphs[state, slot] = graph

    steps = _packet_steps(totals, first, second, cdf)
    base_a = totals[first] - scores[i, old_a]
    base_b = totals[second] - scores[i, old_b]
    pair_cost = np.empty((width, width))
    for a in range(width):
        total_a = base_a + scores[i, a]
        for b in range(width):
            total_b = base_b + scores[i, b]
            value = -packet_weight * (steps[0, min(total_a, total_b)] + steps[1, max(total_a, total_b)])
            if i > 0:
                value += adjacent_weight * _pair_add_cost(pairs, i - 1, prev_a, a, prev_b, b)
            if i + 1 < n:
                value += adjacent_weight * _pair_add_cost(pairs, i, a, next_a, b, next_b)
            pair_cost[a, b] = value

    best_first, best_second = old_first, old_second
    best_value = (pair_cost[old_a, old_b] +
                  _graph_cost(old_first, residual, weights, ids, counts, lengths) +
                  _graph_cost(old_second, residual, weights, ids, counts, lengths) +
                  2 * _overlap(old_first, old_second, weights, ids, counts, lengths))
    for a in range(width):
        for b in range(width):
            constant = pair_cost[a, b]
            for ga in range(limit):
                partial = constant + values[a, ga]
                if partial + values[b, 0] >= best_value - 1e-10:
                    break
                for gb in range(limit):
                    lower_bound = partial + values[b, gb]
                    if lower_bound >= best_value - 1e-10:
                        break
                    first_graph, second_graph = graphs[a, ga], graphs[b, gb]
                    value = lower_bound + 2 * _overlap(first_graph, second_graph, weights, ids, counts, lengths)
                    if value < best_value - 1e-10:
                        best_value, best_first, best_second = value, first_graph, second_graph

    a, b = states[best_first], states[best_second]
    totals[first] = base_a + scores[i, a]
    totals[second] = base_b + scores[i, b]
    if i > 0:
        pairs[i - 1, prev_a, a] += 1
        pairs[i - 1, prev_b, b] += 1
    if i + 1 < n:
        pairs[i, a, next_a] += 1
        pairs[i, b, next_b] += 1
    rows[first, i], rows[second, i] = best_first, best_second
    _update_features(best_first, 1, residual, ids, counts, lengths)
    _update_features(best_second, 1, residual, ids, counts, lengths)
    return best_first != old_first or best_second != old_second


@njit
def _optimize(rows, offsets, states, ids, counts, lengths, targets, weights, scores,
              state_counts, adjacent, adjacent_weight, cdf, packet_weight,
              row_orders, pair_orders, refinement_orders):
    replicas, n = rows.shape
    total_range = len(cdf) + 1
    residual = -targets.copy()
    pairs = -adjacent.copy()
    totals = np.zeros(replicas, np.int64)
    for row in range(replicas):
        for i in range(n):
            graph = rows[row, i]
            state = states[graph]
            totals[row] += scores[i, state]
            _update_features(graph, 1, residual, ids, counts, lengths)
            if i > 0:
                pairs[i - 1, states[rows[row, i - 1]], state] += 1

    width = scores.shape[1]
    row_cost = np.empty((n, width, total_range))
    row_prev = np.empty((n, width, total_range), np.int64)
    best_graph = np.empty((n, width), np.int64)
    swap_cost = np.empty((n, 2, total_range))
    swap_prev = np.empty((n, 2, total_range), np.int64)
    row_states = np.empty((n, 2), np.int64)
    for sweep in range(len(row_orders)):
        changed = False
        for row in row_orders[sweep]:
            changed |= _best_row(row, rows, totals, residual, pairs, offsets, states,
                                 ids, counts, lengths, scores, state_counts, weights,
                                 adjacent_weight, packet_weight, cdf, row_cost, row_prev, best_graph)
        for first, second in pair_orders[sweep]:
            changed |= _swap_rows(first, second, rows, totals, pairs, states, scores,
                                   adjacent_weight, packet_weight, cdf, swap_cost,
                                   swap_prev, row_states)
        for sentence, first, second in refinement_orders[sweep]:
            changed |= _refine_pair(sentence, first, second, rows, totals, residual,
                                    pairs, offsets, states, ids, counts, lengths, scores,
                                    state_counts, weights, adjacent_weight, packet_weight, cdf)
        if not changed and sweep >= 2:
            break
    return residual, pairs, totals


def decode_report(report):
    sentences = [_Sentence(sentence) for sentence in report["sentences"]]
    if all(len(sentence.choices) == 1 for sentence in sentences):
        return [[list(sentence.choices[0]) for sentence in sentences] for _ in range(_REPLICAS)]
    n = len(sentences)
    total = sum(sentence.mass for sentence in sentences)
    modes, transitions = _posterior(report, sentences)
    suffix, after, cdf = _score_distribution(sentences, modes[0], transitions, total)
    offsets, states, ids, counts, lengths, targets, scales, categories = _pack_features(sentences, modes)
    state_counts = np.array([len(sentence.scores) for sentence in sentences])
    width = max(state_counts)
    scores = np.zeros((n, width), dtype=np.int64)
    adjacent = np.zeros((n - 1, width, width))
    score_targets = np.zeros((n, width))
    feature_offsets = np.cumsum([0] + [len(sentence.feature_ids) for sentence in sentences])
    for i, sentence in enumerate(sentences):
        scores[i, :state_counts[i]] = sentence.scores
        score_targets[i, :state_counts[i]] = _REPLICAS * (modes[i] @ sentence.score_given_mode)
        if i + 1 < n:
            pair_modes = modes[i, :, None] * transitions[i]
            next_score = sentences[i + 1].score_given_mode
            adjacent[i, :state_counts[i], :state_counts[i + 1]] = (
                _REPLICAS * sentence.score_given_mode.T @ pair_modes @ next_score
            )

    rng = np.random.default_rng(5071)
    row_pairs = np.array([(a, b) for a in range(_REPLICAS) for b in range(a + 1, _REPLICAS)])
    cdf_counts = np.ascontiguousarray(cdf[:-1] * _REPLICAS)
    floor = np.abs(cdf_counts - np.rint(cdf_counts)).sum()
    denominator = floor + 0.00050 * total * _REPLICAS
    quantization_loss = floor / denominator
    adjacent_weight = _LIMITS[0] / _LIMITS[3] * n / (n - 1)
    weights = scales * (_LIMITS[0] / _LIMITS[:3])[categories]
    packet_weight = _LIMITS[0] * _REPLICAS**2 * n / denominator
    best_quality = np.inf
    best_rows = None
    # Work in units of ensemble counts. Rescale the five loss terms using
    # their pooled limits, then try different priorities for difficult packets.
    priorities = np.ones(5)
    for restart in range(5):
        if restart in (0, 4):
            rows = _initial_ensemble(sentences, modes, transitions, suffix, after, cdf, offsets, rng)
        elif restart == 2:
            permutations = np.stack([rng.permutation(_REPLICAS) for _ in range(n)])
            rows = _balanced_start(
                offsets, states, ids, counts, lengths, targets, weights * priorities[categories],
                score_targets, feature_offsets, permutations, priorities[3] * adjacent_weight,
            )
        else:
            rows = best_rows.copy()
        sweeps = 12 if offsets[-1] < 22000 else 8
        refinement_count = 16 if offsets[-1] < 22000 else 8
        row_orders = np.stack([rng.permutation(_REPLICAS) for _ in range(sweeps)])
        pair_orders = np.stack([row_pairs[rng.permutation(len(row_pairs))] for _ in range(sweeps)])
        refinement_orders = np.empty((sweeps, n * refinement_count, 3), np.int64)
        for sweep in range(sweeps):
            for j, i in enumerate(rng.permutation(n)):
                section = refinement_orders[sweep, j * refinement_count:(j + 1) * refinement_count]
                section[:, 0] = i
                section[:, 1:] = row_pairs[rng.choice(len(row_pairs), refinement_count, replace=False)]
        strength = (1.1, 1.4, 0.65, 2.5, 1.0)[restart]
        residual, pairs, totals = _optimize(
            rows, offsets, states, ids, counts, lengths, targets, weights * priorities[categories], scores,
            state_counts, adjacent, priorities[3] * adjacent_weight,
            cdf_counts, strength * priorities[4] * packet_weight,
            row_orders, pair_orders, refinement_orders,
        )
        losses = np.empty(5)
        errors = np.bincount(categories, scales * residual**2, minlength=3)
        losses[:3] = errors / (_REPLICAS**2 * n)
        losses[3] = np.sum(pairs**2) / (_REPLICAS**2 * (n - 1))
        empirical = np.cumsum(np.bincount(totals, minlength=total + 1))[:-1]
        losses[4] = np.abs(empirical - cdf_counts).sum() / denominator
        ratios = losses / _LIMITS
        # Judge score distribution against the headroom above its own quantization floor.
        ratios[4] = max(0., losses[4] - quantization_loss) / (_LIMITS[4] - quantization_loss)
        quality = ratios.sum() + 1.5 * np.maximum(ratios - 0.9, 0.).sum()
        if quality < best_quality:
            best_quality, best_rows = quality, rows.copy()
            priorities = np.clip(0.65 + ratios**2 / 2, 0.65, 2.5)
            priorities[4] = np.clip(0.9 + ratios[4], 0.9, 2.5)
        if max(ratios) < 0.65:
            break

    return [
        [list(sentence.choices[graph - offsets[i]]) for i, (sentence, graph) in enumerate(zip(sentences, row))]
        for row in best_rows
    ]
