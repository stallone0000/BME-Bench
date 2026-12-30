"""Batch-local molecule inference with a persistent index of committed families."""

from collections import Counter, defaultdict
from copy import copy
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from math import log1p

from families import UMIFilter


@lru_cache(maxsize=11)
def _subsequence_positions(length):
    return tuple(combinations(range(length), 7))


def _signatures(umi):
    if len(umi) == 9:
        return {umi[:i] + umi[i+1:j] + umi[j+1:]
                for i in range(8) for j in range(i+1, 9)}
    return {bytes(umi[i] for i in positions)
            for positions in _subsequence_positions(len(umi))}


class UmiIndex:
    def __init__(self):
        self.buckets = defaultdict(set)
        self.keys = defaultdict(set)

    def add(self, umi, value):
        if umi not in self.keys:
            for signature in _signatures(umi):
                self.buckets[signature].add(umi)
        self.keys[umi].add(value)

    def lookup(self, signatures):
        found = set()
        for signature in signatures:
            found.update(self.buckets.get(signature, ()))
        return {key for umi in found for key in self.keys[umi]}


def _junction(read):
    blocks = read.corrected_exons
    return blocks[-2][1], blocks[-1][0]


def _end(read):
    return read.corrected_exons[-1][1]


class Family:
    def __init__(self, read):
        self.junction = _junction(read)
        self.region = self.junction, _end(read) // 8
        self.first_junction = None
        self.ends = Counter()
        self.starts = Counter()
        self.size = 0
        self.history = []
        self.add(read)

    def add(self, read):
        blocks = read.corrected_exons
        if len(blocks) == 3:
            self.first_junction = blocks[0][1], blocks[1][0]
        self.ends[_end(read)] += 1
        self.starts[(len(blocks), blocks[0][0])] += 1
        self.size += 1

    def remember(self, reads):
        for read in reads:
            evidence = read.evidence
            if evidence.anchor >= 5 and len(self.history) < 6:
                self.history.append(evidence.snapshot())

    def affinity(self, read):
        if _junction(read) != self.junction:
            return None
        blocks = read.corrected_exons
        if len(blocks) == 3 and self.first_junction not in (None, (blocks[0][1], blocks[1][0])):
            return None
        end = _end(read)
        if end < max(self.ends) - 8 or end > min(self.ends) + 8:
            return None
        mean_end = sum(x * n for x, n in self.ends.items()) / self.size
        first = read.corrected_exons[0][0]
        exon_count = len(read.corrected_exons)
        beginning = max((1.15 - 0.13 * abs(first - start)
                         for count, start in self.starts if count == exon_count),
                        default=0)
        return 0.95 - 0.17 * abs(end - mean_end) + max(0, beginning)


class GeneState:
    def __init__(self, tags, fragments):
        tag_ids = {tag: i for i, tag in enumerate(tags)}
        self.fragments = {(tag_ids[tag], umi.encode("ascii")): count
                          for tag, umi, count in fragments}
        self.fragment_index = UmiIndex()
        self.fragment_abundance = Counter()
        self.fragments_by_tag = defaultdict(list)
        for key, count in sorted(self.fragments.items()):
            self.fragment_index.add(key[1], key)
            self.fragments_by_tag[key[0]].append(key)
            self.fragment_abundance[key[0]] += min(4, log1p(count))
        self.fragment_priors = {}
        for (tag, umi), count in self.fragments.items():
            density = log1p(len(self.fragments_by_tag[tag]) / 16)
            prior = min(9.7, 6.7 + 0.72 * log1p(count)) - 0.75 * density
            if count <= 3:
                neighbor = max(self.fragments.get((tag, umi[:i] + bytes((base,)) + umi[i+1:]), 0)
                               for i in range(9) for base in b"ACGT" if base != umi[i])
                if neighbor >= 5 * count:
                    prior -= min(2.5, 0.55 * log1p(neighbor / count))
            self.fragment_priors[tag, umi] = prior
        self.families = {}
        self.by_region = defaultdict(set)
        self.family_index = UmiIndex()
        self.tag_counts = Counter()

    def nearby(self, read):
        junction = _junction(read)
        end = _end(read)
        return set().union(*(self.by_region.get((junction, bucket), ())
                             for bucket in range((end - 8) // 8, (end + 8) // 8 + 1)))

    def register(self, key, family):
        self.families[key] = family
        self.by_region[family.region].add(key)
        self.family_index.add(key[1], key)
        self.tag_counts[key[0]] += 1

    def commit(self, key, reads):
        observed = reads
        if key not in self.families:
            family = Family(reads[0])
            self.register(key, family)
            reads = reads[1:]
        for read in reads:
            self.families[key].add(read)
        self.families[key].remember(observed)


def _seed_scores(evidence):
    pairs = sorted((tag, umi) for umi, tags in evidence.proposals.items() for tag in tags)
    scores = evidence.score(pairs)
    by_umi = {}
    for (tag, umi), score in zip(pairs, scores):
        if score >= evidence.best - 12:
            by_umi[umi] = max(score, by_umi.get(umi, -10000))
    rank = sorted(by_umi, key=lambda umi: (-by_umi[umi], umi))
    keep = {umi for umi in rank[:24] if by_umi[umi] >= by_umi[rank[0]] - 5}
    retained = defaultdict(list)
    for key, score in zip(pairs, scores):
        if key[1] in keep and score >= by_umi[key[1]] - 10:
            retained[key[1]].append((key, score))
    result = {}
    for umi in rank[:24]:
        if umi in keep:
            budget = 18 if by_umi[umi] > by_umi[rank[0]] - 1 else 6
            for key, score in sorted(retained[umi], key=lambda item: (-item[1], item[0]))[:budget]:
                result[key] = score
    return result


def _cluster(edges, reads, current):
    """Choose one compatible junction and 3-prime interval for a new family."""
    groups = defaultdict(list)
    for i, score in edges:
        improvement = score - current[i]
        if improvement > 0:
            groups[_junction(reads[i])].append((_end(reads[i]), i, improvement))
    best = 0
    members = ()
    for junction_group in groups.values():
        shortened = []
        full_length = defaultdict(list)
        for edge in junction_group:
            blocks = reads[edge[1]].corrected_exons
            if len(blocks) == 3:
                full_length[blocks[0][1], blocks[1][0]].append(edge)
            else:
                shortened.append(edge)
        groups_to_check = (group + shortened for group in full_length.values()) if full_length else (shortened,)
        for group in groups_to_check:
            gain, selected = _end_cluster(group)
            if gain > best + 1e-8:
                best, members = gain, selected
    return best, members


def _end_cluster(group):
    best = 0
    best_interval = (0, 0)
    group.sort()
    left = 0
    total = 0
    for right, (end, _, improvement) in enumerate(group):
        total += improvement
        while end - group[left][0] > 8:
            total -= group[left][2]
            left += 1
        if total > best + 1e-8:
            best = total
            best_interval = left, right + 1
    start, stop = best_interval
    return best, tuple(i for _, i, _ in group[start:stop])


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.genes = {}

    def _construct_umi_dict(self, molecule_list):
        if not molecule_list:
            return {}
        reads = molecule_list
        tags = reads[0].evidence.tags
        state = self.genes.get(self.gene)
        if state is None:
            state = self.genes[self.gene] = GeneState(tags, self.short_reads)

        seeds = [_seed_scores(read.evidence) for read in reads]
        batch = defaultdict(UmiIndex)
        seed_sites = defaultdict(set)
        local_seeds = defaultdict(set)
        confident = Counter()
        for read, seed in zip(reads, seeds):
            junction = _junction(read)
            for key, score in seed.items():
                if score >= read.evidence.best - 6:
                    seed_sites[junction, key].add(_end(read))
            if seed and read.evidence.anchor > 7:
                strongest = max(seed.values())
                local_seeds[junction, _end(read) // 5].update(
                    key for key, score in seed.items() if score >= strongest - 1.5
                )
            score = read.evidence.tag_scores
            good = (score >= read.evidence.best - 4.5).nonzero()[0]
            if len(good) == 1 and read.evidence.anchor > 10:
                confident[int(good[0])] += 1
        for junction, key in seed_sites:
            batch[junction].add(key[1], key)

        abundance = [0.56 * log1p(state.tag_counts[i] + 0.26 * state.fragment_abundance[i]
                                  + 0.45 * confident[i])
                     for i in range(len(tags))]
        maximum_abundance = max(abundance)
        abundance = [max(-3.1, value - maximum_abundance) for value in abundance]

        edges = defaultdict(list)
        current = []
        floors = []
        assignments = []
        seed_strength = {}
        refinements = []
        for i, (read, seed) in enumerate(zip(reads, seeds)):
            evidence = read.evidence
            junction = _junction(read)
            end = _end(read)
            signatures = set().union(*(_signatures(raw) for raw in evidence.windows))
            candidates = state.fragment_index.lookup(signatures)
            candidates.update(key for key in batch[junction].lookup(signatures)
                              if any(abs(end - site) <= 8 for site in seed_sites[junction, key]))
            compatible = {}
            nearby = state.nearby(read)
            if len(nearby) > 140:
                nearby.intersection_update(state.family_index.lookup(signatures) | candidates | seed.keys())
            for key in sorted(nearby):
                affinity = state.families[key].affinity(read)
                if affinity is not None:
                    compatible[key] = affinity
            candidates.update(compatible)
            tag_rank = sorted(range(len(tags)), key=lambda tag: (-evidence.tag_scores[tag], tag))
            if evidence.anchor > 2:
                for tag in tag_rank[:16]:
                    if evidence.tag_scores[tag] < evidence.best - 12:
                        break
                    catalog = state.fragments_by_tag[tag]
                    if len(catalog) <= 160:
                        candidates.update(catalog)
                    if len(candidates) > 350:
                        break
                for bucket in range((end - 8) // 5, (end + 8) // 5 + 1):
                    nearby = local_seeds.get((junction, bucket), ())
                    if len(nearby) <= 125:
                        candidates.update(key for key in nearby
                                          if any(abs(end - site) <= 8
                                                 for site in seed_sites.get((junction, key), ())))

            pairs = sorted(key for key in candidates if key not in seed
                           and (evidence.tag_scores[key[0]] >= evidence.best - 19
                                or (key in compatible and evidence.anchor < 12)))
            scores = dict(zip(pairs, evidence.score(pairs)))
            scores.update(seed)
            plausible = sorted(scores, key=lambda key: (-scores[key], key))[:20]
            refinements.append(plausible)
            ranked = []
            for key, score in scores.items():
                family = state.families.get(key)
                fragment = state.fragments.get(key, 0)
                tag_prior = abundance[key[0]]
                if fragment:
                    tag_prior *= 0.55
                relative = score - evidence.best
                if family is not None:
                    if key not in compatible:
                        continue
                    relative += (7.4 + compatible[key]
                                 + min(1.8, 0.57 * log1p(family.size)))
                elif fragment:
                    relative += state.fragment_priors[key]
                if relative >= -16:
                    ranked.append((relative + tag_prior, key))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            best = ranked[0][0] if ranked else -100
            floor = max(best - 9.4, -13 if evidence.anchor > 5 else -8)
            floors.append(floor)
            current.append(floor)
            assignments.append(None)
            for score, key in ranked[:72]:
                if score < floor:
                    break
                if key in compatible:
                    if score > current[i]:
                        current[i] = score
                        assignments[i] = key
                else:
                    edges[key].append((i, score))
                    strength = scores[key] - evidence.best
                    seed_strength[key] = max(strength, seed_strength.get(key, -100))

        established = defaultdict(list)
        for i, key in enumerate(assignments):
            if key is not None:
                established[key].append((i, current[i]))
        for neighbors in established.values():
            if len(neighbors) > 1:
                _, kept = _cluster(neighbors, reads, floors)
                kept = set(kept)
                for i, _ in neighbors:
                    if i not in kept:
                        current[i] = floors[i]
                        assignments[i] = None

        # Open families by how much they improve explanation of this batch.
        # Existing committed families start open, even after a batch gap.
        heap = []
        opening_costs = {}
        for key, neighbors in edges.items():
            cost = 5.4 if key in state.fragments else 8.05
            cost += max(0, -seed_strength[key] - 3.0) * 0.28
            opening_costs[key] = cost
            gain, _ = _cluster(neighbors, reads, current)
            gain -= cost
            if gain > 0:
                heappush(heap, (-gain, key))
        opened = {}
        while heap:
            _, key = heappop(heap)
            gain, members = _cluster(edges[key], reads, current)
            gain -= opening_costs[key]
            if gain <= 1e-7:
                continue
            if heap and gain < -heap[0][0] - 1e-7:
                heappush(heap, (-gain, key))
                continue
            scores = dict(edges[key])
            representative = min(members, key=lambda i: (-scores[i], reads[i].read_id))
            family = Family(reads[representative])
            for i in members:
                current[i] = scores[i]
                assignments[i] = key
                if i != representative:
                    family.add(reads[i])
            opened[key] = family

        # Re-rank only the newly opened hypotheses with a modest geometry
        # and support term. Keep the selected family's extent consistent.
        for key, family in opened.items():
            members = [(i, score) for i, score in edges[key]
                       if family.affinity(reads[i]) is not None]
            for i, score in members:
                if assignments[i] == key:
                    current[i] = score + 0.46 * family.affinity(reads[i]) + 0.38 * log1p(family.size)
        for key, family in opened.items():
            for i, score in edges[key]:
                affinity = family.affinity(reads[i])
                if affinity is not None:
                    score += 0.46 * affinity + 0.38 * log1p(family.size)
                    if score > current[i] + 0.1:
                        # The inferred latent end must stay within four
                        # bases of every batch copy accepted for this key.
                        if assignments[i] != key:
                            family.add(reads[i])
                        current[i] = score
                        assignments[i] = key

        self._rescue_geometry(state, reads, assignments)
        result = defaultdict(list)
        for i, key in enumerate(assignments):
            if key is not None:
                result[key].append(reads[i])
        result = self._refine_committed(state, result, reads, refinements)
        for key, group in result.items():
            state.commit(key, group)
        return {(tags[tag], umi.decode("ascii")): group for (tag, umi), group in result.items()}

    def _rescue_geometry(self, state, reads, assignments):
        # When the front end picks the insert window, the tag cassette is
        # unavailable. Only use a uniquely close mapped family in that case.
        uncertain = [i for i, read in enumerate(reads)
                     if assignments[i] is None and read.evidence.anchor < 1]
        if not uncertain:
            return
        local = defaultdict(set)
        geometry = {}
        for read, key in zip(reads, assignments):
            if key is None:
                continue
            if key not in geometry:
                if key in state.families:
                    family = copy(state.families[key])
                    family.ends = family.ends.copy()
                    family.starts = family.starts.copy()
                else:
                    family = Family(read)
                    geometry[key] = family
                    local[family.region].add(key)
                    continue
                geometry[key] = family
            geometry[key].add(read)
        for i in uncertain:
            read = reads[i]
            junction = _junction(read)
            end = _end(read)
            nearby = state.nearby(read)
            for bucket in range((end - 8) // 8, (end + 8) // 8 + 1):
                nearby.update(local.get((junction, bucket), ()))
            matches = []
            for key in sorted(nearby):
                family = geometry.get(key) or state.families[key]
                affinity = family.affinity(read)
                if affinity is not None:
                    matches.append((affinity, key))
            matches.sort(reverse=True)
            if matches and matches[0][0] >= 1.25:
                if len(matches) == 1 or matches[0][0] > matches[1][0] + 0.85:
                    assignments[i] = matches[0][1]
                    key = assignments[i]
                    if key not in geometry:
                        family = copy(state.families[key])
                        family.ends = family.ends.copy()
                        family.starts = family.starts.copy()
                        geometry[key] = family
                    geometry[key].add(read)

    def _refine_committed(self, state, result, reads, refinements):
        alternatives = {read.read_id: keys for read, keys in zip(reads, refinements)}
        published = {}
        for key, group in result.items():
            family = state.families.get(key)
            if family is None or not family.history or key in state.fragments:
                published[key] = group
                continue
            # Reconsider only the key for the new reads. Earlier outputs
            # remain committed even if the accumulated evidence favors a
            # different sequence.
            support = Counter(
                candidate
                for read in group
                for candidate in alternatives[read.read_id]
                if candidate not in result and candidate not in state.families
                and candidate not in published
            )
            if not support:
                published[key] = group
                continue
            shortlist = sorted(support, key=lambda candidate: (-support[candidate], candidate))
            candidates = [key, *shortlist[:48]]
            current = sorted((read for read in group if read.evidence.anchor >= 5),
                             key=lambda read: (-read.evidence.anchor, read.read_id))
            observations = family.history + [read.evidence for read in current[:12]]
            totals = [0.0] * len(candidates)
            for evidence in observations:
                scores = evidence.score(candidates)
                for i, score in enumerate(scores):
                    # A badly corrupted observation should not veto an
                    # otherwise consistent consensus.
                    totals[i] += max(-13, score - evidence.best)
            for i, candidate in enumerate(candidates):
                if candidate in state.fragments:
                    totals[i] += 4
            best = max(range(len(candidates)), key=totals.__getitem__)
            revised = candidates[best]
            if best != 0 and totals[best] >= totals[0] + 2.25:
                del state.families[key]
                state.by_region[family.region].remove(key)
                state.tag_counts[key[0]] -= 1
                state.register(revised, family)
                published[revised] = group
            else:
                published[key] = group
        return published
