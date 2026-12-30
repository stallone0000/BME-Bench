"""Joint reconstruction of molecule families within one mapped gene."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from heapq import nsmallest
from math import log

from anchors import BarcodeDetector
from families import UMIFilter


_LINKER = BarcodeDetector.LINKER.encode()
_VALID = (b"ACGT",) * 7 + (b"ACG",) * 2


def _fourmers(seq):
    return {seq[i:i + 4] for i in range(len(seq) - 3)}


def _initial_umi(call):
    return call.upper().replace(b"N", b"A")


def _splice_conflict(a, b):
    # Each intron must be compatible with every observed exon of the other read.
    return any(
        left < end and start < right
        for (before, left), (right, after) in zip(a, a[1:])
        for start, end in b
    ) or any(
        left < end and start < right
        for (before, left), (right, after) in zip(b, b[1:])
        for start, end in a
    )


def _coordinate_score(read, reference, rarity):
    a, b = read.corrected_exons, reference.corrected_exons
    if _splice_conflict(a, b):
        return -48
    score = 0
    close = 0
    for axis, x, y in ((0, a[0][0], b[0][0]), (1, a[-1][1], b[-1][1])):
        delta = abs(x - y)
        if delta <= 8:
            close += 1
            score += rarity[axis][x] - delta * 0.75
        else:
            score -= 11
    return score + (10 if close == 2 else 0)


@dataclass
class Molecule:
    key: tuple
    members: dict = field(default_factory=dict)

    def coordinate_score(self, read, rarity):
        if len(self.members) <= 16:
            references = self.members.values()
        else:
            # Bound work on deep families. Members were inserted in confidence order.
            references = self.references
        best = max((_coordinate_score(read, other, rarity)
                    for other in references if other.read_id != read.read_id and other.read_id in self.members),
                   default=-25)
        return best

    def add(self, read):
        self.members[read.read_id] = read
        if len(self.members) in (16, 24, 48, 96) or (
            len(self.members) > 96 and len(self.members) % 128 == 0
        ):
            ordered = sorted(self.members.values(), key=lambda r: (r.span, r.read_id))
            self.references = ordered[::max(1, len(ordered) // 13)]
            self.references.append(ordered[-1])


class Gene:
    def __init__(self, reads):
        self.reads = reads
        self.families = {}
        self.index = defaultdict(set)
        self.endpoints = defaultdict(set)
        self.locations = defaultdict(set)
        self.feature_cache = {}
        self.seed_mers = {}
        self.support = Counter()
        distinct = defaultdict(set)
        self.exact_support = Counter()
        self.rarity = self._endpoint_rarity()
        for read in reads:
            tags = read.evidence.tags
            if len(tags) == 1 or tags[0].score - tags[1].score >= 28:
                self.support[tags[0].tag] += 1
                a = tags[0]
                distinct[a.tag].add(_initial_umi(a.call))
                if a.call.isupper() and a.end - a.start == 9:
                    self.exact_support[a.tag, a.call] += 1
        self.density_penalty = {
            tag: max(0, min(71, 14 * log(len(keys) / 24)))
            for tag, keys in distinct.items()
        }
        self.max_support = max(self.support.values(), default=0)

    def _endpoint_rarity(self):
        # Count distinct putative molecules to keep PCR jackpots from inflating
        # the estimated background frequency of a mapped endpoint.
        seen = set()
        hist = [[0] * 4097 for _ in range(2)]
        for read in self.reads:
            a = read.evidence.tags[0]
            x, y = read.corrected_exons[0][0], read.corrected_exons[-1][1]
            k = a.tag, _initial_umi(a.call), x // 12, y // 12
            if k in seen:
                continue
            seen.add(k)
            hist[0][x] += 1
            hist[1][y] += 1
        result = []
        for axis in hist:
            cumulative = [0]
            for count in axis:
                cumulative.append(cumulative[-1] + count)
            result.append([
                min(26, max(1, 7.0 * log((len(seen) + 22) /
                    (cumulative[min(4097, x + 9)] - cumulative[max(0, x - 8)] + 5))))
                for x in range(4097)
            ])
        return result

    def _tag_prior(self, tag):
        return max(-20, 5 * log((self.support[tag] + 4) / (self.max_support + 4)))

    @staticmethod
    def _endpoint_keys(read, tag):
        exons = read.corrected_exons
        return (tag, 0, exons[0][0] // 9), (tag, 1, exons[-1][1] // 9)

    def _create(self, key):
        family = self.families[key] = Molecule(key)
        tag, umi = key
        if umi not in self.seed_mers:
            self.seed_mers[umi] = _fourmers(umi)
        for mer in self.seed_mers[umi]:
            self.index[tag, mer].add(umi)
        return family

    def _add(self, family, read):
        family.add(read)
        for key in self._endpoint_keys(read, family.key[0]):
            self.endpoints[key].add(family.key[1])
            self.locations[key[1:]].add(family.key)

    @staticmethod
    def _clean(evidence, a):
        return (evidence.tag_extent >= 60 and a.end - a.start == 9
                and a.call.isupper() and a.score >= 10 * evidence.tag_extent - 15)

    def _features(self, read, a):
        key = read.read_id, a.tag
        if key not in self.feature_cache:
            umi = _initial_umi(a.call)
            raw = read.evidence.sequence[max(0, a.start - 1):a.end + 1]
            self.feature_cache[key] = umi, _fourmers(raw) | _fourmers(umi)
        return self.feature_cache[key]

    def _candidates(self, read, alignment, umi, mers):
        tag = alignment.tag
        hits = set().union(*(self.index.get((tag, mer), ()) for mer in mers))
        # Endpoint bins also rescue observations with multiple UMI indels.
        endpoint_hits = Counter()
        for spot, axis, coordinate in self._endpoint_keys(read, tag):
            for offset in (-1, 0, 1):
                nearby = self.endpoints.get((spot, axis, coordinate + offset), ())
                if len(nearby) <= 65:
                    endpoint_hits.update(nearby)
        hits.update(endpoint_hits)
        if len(hits) > 140:
            hits = set(nsmallest(
                140, hits, key=lambda u: (-len(self.seed_mers[u] & mers)
                                         - 2 * endpoint_hits[u], u),
            ))
        hits.add(umi)
        return sorted(hits)

    def choose(self, read):
        evidence = read.evidence
        best = None
        best_score = float("-inf")
        preferred = evidence.tags[0]
        linker = evidence.sequence.find(_LINKER, 0, len(evidence.sequence) - 6)
        clean = self._clean(evidence, preferred)
        for a in evidence.tags:
            if clean and a.score < preferred.score - 20:
                continue
            prior = self._tag_prior(a.tag)
            if a is not preferred and linker >= 0:
                observed_left = min(8, linker)
                positions = (*range(linker - observed_left, linker),
                             *range(linker + len(_LINKER), linker + len(_LINKER) + 6))
                top = preferred.tag[8 - observed_left:]
                if all(evidence.sequence[j] == ord(base) for j, base in zip(positions, top)):
                    alternate = a.tag[8 - observed_left:]
                    prior -= 31 * sum(
                        evidence.quality[j] >= 17 and x != y
                        for j, x, y in zip(positions, top, alternate)
                    )
            density = self.density_penalty.get(a.tag, 0)
            if a.score + prior + 175 < best_score:
                continue
            own, mers = self._features(read, a)
            # Starting a new family uses the unrestricted UMI likelihood. The
            # consensus step estimates the bases that were unobserved here.
            new_score = a.score + prior
            if new_score > best_score:
                best, best_score = (a.tag, own), new_score
            candidates = [own] if clean else self._candidates(read, a, own, mers)
            for umi, likelihood in zip(candidates, evidence.score(a, candidates)):
                key = a.tag, umi
                family = self.families.get(key)
                if family is None:
                    continue
                n = len(family.members) - (read.read_id in family.members)
                if n == 0 or likelihood + prior + 175 < best_score:
                    continue
                mapped = family.coordinate_score(read, self.rarity)
                score = likelihood + prior + 100 - density + mapped + min(34, 10 * log(n + 0.25))
                if umi != own and a.call == own and a.end - a.start == 9:
                    differences = [i for i in range(9) if umi[i] != own[i]]
                    if len(differences) == 1:
                        i = differences[0]
                        if evidence.quality[a.start + i] >= 17:
                            score -= 59 if 0 < i < 8 else 44
                        if self.exact_support[a.tag, own] >= 2 and self.exact_support[a.tag, umi] >= 2:
                            continue
                        if self.exact_support[a.tag, own] >= 2:
                            score -= 32
                if score > best_score:
                    best, best_score = key, score
        return best

    def _read_rank(self, read):
        a = read.evidence.tags[0]
        margin = min(55, a.score - read.evidence.tags[1].score) if len(read.evidence.tags) > 1 else 55
        uncertain = sum(base >= 97 for base in a.call)
        raw_q = read.evidence.quality[a.start:a.end]
        return (uncertain * 25 + abs(len(raw_q) - 9) * 15
                + sum(q < 17 for q in raw_q) * 3 - margin * 0.38,
                -a.score, read.read_id)

    @staticmethod
    def _variants(umi):
        variants = {umi}
        for i, bases in enumerate(_VALID):
            variants.update(umi[:i] + bytes((base,)) + umi[i + 1:] for base in bases)
        return variants

    def _consensus(self, family):
        tag, umi = family.key
        if not family.members:
            return umi
        observations = []
        for read in family.members.values():
            a = next((a for a in read.evidence.tags if a.tag == tag), None)
            if a is not None:
                observations.append((read.evidence, a))
        if not observations:
            return umi
        pristine = Counter(a.call for evidence, a in observations if self._clean(evidence, a))
        if pristine:
            return pristine.most_common(1)[0][0]
        # Most families already have a perfectly supported common UMI.
        if all(a.call == umi and a.end - a.start == 9 for _, a in observations):
            return umi
        for step in range(3):
            variants = self._variants(umi)
            for _, a in observations:
                variants.add(_initial_umi(a.call))
                if a.call.count(b"n") or a.end - a.start != 9:
                    shortened = a.call.upper().replace(b"N", b"")
                    if len(shortened) == 8:
                        for i, bases in enumerate(_VALID):
                            variants.update(shortened[:i] + bytes((base,)) + shortened[i:]
                                            for base in bases)
            if step == 0 and len(observations) > 1:
                calls = {_initial_umi(a.call) for _, a in observations}
                if len(calls) > 1:
                    for i in range(9):
                        shortened = umi[:i] + umi[i + 1:]
                        for j, bases in enumerate(_VALID):
                            variants.update(shortened[:j] + bytes((base,)) + shortened[j:]
                                            for base in bases)
            variants.add(umi)
            ordered = sorted(u for u in variants if u[-1] != 84 and u[-2] != 84)
            scores = [0] * len(ordered)
            for evidence, a in observations:
                for i, score in enumerate(evidence.score(a, ordered)):
                    scores[i] += score - a.score
            best = max(range(len(ordered)), key=lambda i: (scores[i], ordered[i] == umi))
            revised = ordered[best]
            if revised == umi:
                break
            umi = revised
        return umi

    def _refine(self):
        new_families = {}
        for family in self.families.values():
            if not family.members:
                continue
            key = family.key[0], self._consensus(family)
            new_families.setdefault(key, []).extend(family.members.values())
        self.families.clear()
        self.index.clear()
        self.endpoints.clear()
        self.locations.clear()
        for key, reads in new_families.items():
            family = self._create(key)
            for read in reads:
                self._add(family, read)

    def _location_only(self, read):
        # The proposed orientation can be an insert-only window. A flat
        # placeholder quality profile identifies those windows in this model.
        first, last = self._endpoint_keys(read, None)
        nearby = []
        for _, axis, bin_index in (first, last):
            nearby.append(set().union(*(self.locations.get((axis, bin_index + offset), ())
                                        for offset in (-1, 0, 1))))
        both = nearby[0] & nearby[1]
        if len(both) > 120:
            return None
        candidates = []
        for key in sorted(both):
            family = self.families[key]
            if not family.members:
                continue
            geometry = family.coordinate_score(read, self.rarity)
            if geometry >= 13:
                candidates.append((geometry + min(19, 6 * log(len(family.members))), key))
        return max(candidates)[1] if candidates else None

    def reconstruct(self):
        blind = [r for r in self.reads if r.evidence.quality.count(15) == 120]
        ordered = sorted((r for r in self.reads if r.evidence.quality.count(15) != 120),
                         key=self._read_rank)
        for read in ordered:
            key = self.choose(read)
            family = self.families.get(key) or self._create(key)
            self._add(family, read)
        self._refine()
        primary = {read_id: family for family in self.families.values()
                   for read_id in family.members}
        # Revisit weak observations after all loci and corrected UMIs are available.
        for read in reversed(ordered):
            family = primary[read.read_id]
            key = self.choose(read)
            if key == family.key:
                continue
            target = self.families.get(key)
            if target is None or not target.members:
                continue
            del family.members[read.read_id]
            self._add(target, read)
        self._refine()
        # Attach these after consensus so an insert-only window cannot distort
        # a UMI or become evidence for another read.
        pending = [(read, self._location_only(read)) for read in blind]
        for read, key in pending:
            if key is None:
                a = read.evidence.tags[0]
                key = a.tag, _initial_umi(a.call)
            family = self.families.get(key) or self._create(key)
            self._add(family, read)
        return {
            (tag, umi.decode()): sorted(family.members.values(), key=lambda r: r.read_id)
            for (tag, umi), family in self.families.items() if family.members
        }


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        return Gene(molecule_list).reconstruct()
