# line 16
cat > spatial_align.c <<'EOF'
#include <math.h>
#include <string.h>

#define WIDTH 76
#define NEG (-10000.0f)

static inline float max2(float x, float y) { return x > y ? x : y; }

static void emissions(const char *seq, const unsigned char *q,
                      float emit[4][WIDTH], float *ins) {
    const char *bases = "ACGT";
    for (int j = 0; j < WIDTH; ++j) {
        ins[j] = q[j] <= 8 ? -0.8f : (q[j] <= 15 ? -2.75f : -8.5f);
        for (int k = 0; k < 4; ++k) {
            if (seq[j] == bases[k])
                emit[k][j] = q[j] <= 8 ? -6.5f : 1.29f;
            else
                emit[k][j] = q[j] <= 8 ? -0.85f : (q[j] <= 16 ? -1.85f : -8.5f);
        }
    }
}

static inline int base(char c) {
    return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3;
}

/* Coordinate j is a boundary before observed base j. */
static void forward(float *row, const char *ref, int n, int left, int right,
                    int clipped, float emit[4][WIDTH], const float *ins) {
    for (int i = 0; i < n; ++i) {
        float *match = emit[base(ref[i])];
        float diagonal = row[left];
        row[left] = left == 0 && clipped ? 0 : diagonal - 3.45f;
        for (int j = left + 1; j <= right; ++j) {
            float previous = row[j];
            row[j] = max2(diagonal + match[j-1],
                          max2(previous - 3.45f, row[j-1] + ins[j-1]));
            diagonal = previous;
        }
    }
}

void spatial_profile(const char *seq, const unsigned char *q, const char *tags,
                     int count, float *profiles, float *tail, float *generic,
                     float *anchor_quality) {
    const char *primer = "TACACGACGCTCTTCCGATCT";
    const char *linker = "TCTTCAGCGTTCCCGAGA";
    float emit[4][WIDTH], ins[WIDTH], primer_row[WIDTH], row[WIDTH];
    float link[42][WIDTH];
    emissions(seq, q, emit, ins);

    float prefix[120];
    prefix[0] = 0;
    for (int j = 0; j < 119; ++j) {
        float value = seq[j] == 'T' ? 1.17f : (q[j] > 16 ? -2.25f : -1.25f);
        prefix[j+1] = prefix[j] + value;
    }
    float best_tail = NEG;
    for (int j = 0; j < WIDTH; ++j) {
        float best = NEG;
        for (int len = 19; len <= 42; ++len) {
            float difference = len - 30;
            float value = prefix[j+len] - prefix[j] - 0.83f * len
                          - 0.049f * difference * difference;
            best = max2(best, value);
        }
        tail[j] = best;
        best_tail = max2(best_tail, best);
    }

    float best_link = NEG;
    for (int start = 0; start < 42; ++start) {
        int end = start + 25;
        row[start] = 0;
        for (int j = start + 1; j <= end; ++j)
            row[j] = row[j-1] + ins[j-1];
        forward(row, linker, 18, start, end, 0, emit, ins);
        for (int j = start + 11; j <= end; ++j) {
            link[start][j] = row[j];
            best_link = max2(best_link, row[j]);
        }
    }
    *anchor_quality = best_link + best_tail;

    primer_row[0] = 0;
    for (int j = 1; j < 42; ++j)
        primer_row[j] = primer_row[j-1] + ins[j-1];
    forward(primer_row, primer, 20, 0, 41, 1, emit, ins);

    for (int k = 0; k < count; ++k) {
        const char *tag = tags + 14 * k;
        float *out = profiles + WIDTH * k;
        memcpy(row, primer_row, 42 * sizeof(float));
        forward(row, tag, 8, 0, 41, 1, emit, ins);
        for (int j = 0; j < WIDTH; ++j)
            out[j] = NEG;
        for (int start = 0; start < 42; ++start) {
            for (int j = start + 11; j <= start + 25; ++j) {
                if (link[start][j] >= best_link - 14)
                    out[j] = max2(out[j], row[start] + link[start][j]);
            }
        }
        forward(out, tag + 8, 6, 0, WIDTH - 1, 0, emit, ins);
    }
    /* The unknown UMI is integrated approximately with a best-base path.
       Its final two reference positions exclude T. */
    memcpy(generic, tail, WIDTH * sizeof(float));
    for (int i = 8; i >= 0; --i) {
        float diagonal = generic[WIDTH-1];
        generic[WIDTH-1] -= 3.45f;
        for (int j = WIDTH-2; j >= 0; --j) {
            float previous = generic[j];
            float match = max2(emit[0][j], max2(emit[1][j], emit[2][j]));
            if (i < 7) match = max2(match, emit[3][j]);
            generic[j] = max2(diagonal + match,
                              max2(previous - 3.45f, generic[j+1] + ins[j]));
            diagonal = previous;
        }
    }
}

void spatial_score(const char *seq, const unsigned char *q, const float *profiles,
                   const float *tail, const char *umis, const int *tags,
                   int count, int low, int high, float *scores) {
    float emit[4][WIDTH], ins[WIDTH], row[WIDTH];
    emissions(seq, q, emit, ins);
    for (int k = 0; k < count; ++k) {
        const float *profile = profiles + WIDTH * tags[k];
        memcpy(row + low, tail + low, (high - low + 1) * sizeof(float));
        for (int i = 8; i >= 0; --i) {
            float *match = emit[base(umis[9*k+i])];
            float diagonal = row[high];
            row[high] -= 3.45f;
            for (int j = high-1; j >= low; --j) {
                float previous = row[j];
                row[j] = max2(diagonal + match[j],
                              max2(previous - 3.45f, row[j+1] + ins[j]));
                diagonal = previous;
            }
        }
        float best = NEG;
        for (int j = low; j <= high - 4; ++j)
            best = max2(best, row[j] + profile[j]);
        scores[k] = best;
    }
}
EOF
# line 20
cat > caller.py <<'EOF'
"""Quality-aware alignment of the tag cassette in the proposed orientation."""

import ctypes
from itertools import product
from pathlib import Path

import numpy as np
from anchors import BarcodeDetector


_WIDTH = 76
_BASES = b"ACGT"
_NON_T = b"ACG"
_FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_ALIGN = ctypes.CDLL(str(Path(__file__).with_name("spatial_align.so")))
_ALIGN.spatial_profile.argtypes = (
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    _FLOATS, _FLOATS, _FLOATS, _FLOATS,
)
_ALIGN.spatial_profile.restype = None
_ALIGN.spatial_score.argtypes = (
    ctypes.c_char_p, ctypes.c_char_p, _FLOATS, _FLOATS, ctypes.c_char_p,
    _INTS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOATS,
)
_ALIGN.spatial_score.restype = None


def _umi_options(raw, quality):
    """Complete one short observation into original-format candidate strings."""
    length = len(raw)
    if length == 9:
        templates = [(raw, quality)]
    elif length == 10:
        templates = [(raw[:i] + raw[i+1:], quality[:i] + quality[i+1:])
                     for i in range(10)]
    elif length == 8:
        templates = [(raw[:i] + b"N" + raw[i:], quality[:i] + b"\x00" + quality[i:])
                     for i in range(9)]
    else:
        return ()

    options = {}
    for observed, scores in templates:
        choices = []
        for i, (base, score) in enumerate(zip(observed, scores)):
            alphabet = _BASES if i < 7 else _NON_T
            if base == ord("N"):
                choices.append(alphabet)
            elif base not in alphabet or score <= 8:
                choices.append(bytes(letter for letter in alphabet if letter != base))
            else:
                choices.append(bytes((base,)))
        if sum(len(letters) > 1 for letters in choices) <= 3:
            for proposal in product(*choices):
                options[bytes(proposal)] = None
        if observed[-2:].find(b"T") == -1 and b"N" not in observed:
            options[observed] = None
    return options


class Evidence:
    __slots__ = ("seq", "q", "profiles", "tail", "tags", "tag_scores", "best",
                 "low", "high", "anchor", "windows", "proposals")

    def __init__(self, seq, q, tags, profiles, tail, generic, anchor):
        self.seq = seq
        self.q = q
        self.tags = tags
        self.profiles = profiles
        self.tail = tail
        self.anchor = anchor

        joint = profiles + generic
        self.tag_scores = joint.max(axis=1)
        self.best = float(self.tag_scores.max())
        positions = np.flatnonzero(joint.max(axis=0) >= self.best - 15)
        self.low = max(0, int(positions[0]) - 2)
        self.high = min(_WIDTH - 1, int(positions[-1]) + 16)
        self.windows, self.proposals = self._windows_and_proposals(joint)

    def _windows_and_proposals(self, joint):
        # Retain different cassette boundaries when the linker, tag or UMI
        # admits an indel. Use the full alignment again when scoring keys.
        starts = joint.max(axis=0)
        preliminary = []
        for start in np.flatnonzero(starts >= self.best - 10):
            tag_column = self.profiles[:, start]
            tag_score = float(tag_column.max())
            for length in (8, 9, 10, 7, 11):
                end = int(start) + length
                if end > self.high:
                    continue
                raw = self.seq[start:end]
                quality = self.q[start:end]
                adjusted_length = min(length, 9)
                # A terminal T requires an error unless it can be the
                # inserted base in a ten-base observation.
                terminal = raw[-2:].count(b"T")
                penalty = 3.1 * abs(length - 9) + 2.9 * terminal
                penalty += 1.6 * sum(score <= 8 for score in quality)
                score = tag_score + float(self.tail[end]) + 1.29 * adjusted_length - penalty
                preliminary.append((score, int(start), raw, quality))
        preliminary.sort(key=lambda item: (-item[0], item[1], item[2]))
        windows = {}
        proposals = {}
        usable = 0
        best_window = preliminary[0][0] if preliminary else -10000
        boundary_limit = 5 if self.anchor > 13 else 7
        for score, start, raw, quality in preliminary:
            if len(windows) < boundary_limit and score >= best_window - 8.5:
                windows.setdefault(raw, None)
            if len(raw) not in (8, 9, 10) or usable >= 4 or score < best_window - 6.5:
                continue
            options = _umi_options(raw, quality)
            if not options:
                continue
            usable += 1
            column = self.profiles[:, start]
            cutoff = float(column.max()) - 8
            candidates = np.flatnonzero((column >= cutoff) & (self.tag_scores >= self.best - 11))
            for umi in options:
                record = proposals.setdefault(umi, set())
                record.update(int(k) for k in candidates)
        return tuple(windows), proposals

    def score(self, pairs):
        if not pairs:
            return ()
        tags = np.fromiter((tag for tag, _ in pairs), dtype=np.int32, count=len(pairs))
        umis = b"".join(umi for _, umi in pairs)
        scores = np.empty(len(pairs), dtype=np.float32)
        _ALIGN.spatial_score(self.seq, self.q, self.profiles, self.tail, umis, tags,
                             len(pairs), self.low, self.high, scores)
        return scores.tolist()


class Caller(BarcodeDetector):
    def __init__(self, whitelist):
        super().__init__(whitelist)
        self.tags = tuple(self.barcode_indexer.seq_list)
        self.encoded_tags = "".join(self.tags).encode("ascii")

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        seq = seq.encode("ascii")
        q = bytes(q)
        profiles = np.empty((len(self.tags), _WIDTH), dtype=np.float32)
        tail = np.empty(_WIDTH, dtype=np.float32)
        generic = np.empty(_WIDTH, dtype=np.float32)
        anchor = np.empty(1, dtype=np.float32)
        _ALIGN.spatial_profile(seq, q, self.encoded_tags, len(self.tags),
                               profiles, tail, generic, anchor)
        return Evidence(seq, q, self.tags, profiles, tail, generic, float(anchor[0]))
EOF
# line 24
cat > umi_filtering.py <<'EOF'
"""Batch-local molecule inference with a persistent index of committed families."""

from collections import Counter, defaultdict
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

    def add(self, umi, value):
        for signature in _signatures(umi):
            self.buckets[signature].add(value)

    def lookup(self, signatures):
        found = set()
        for signature in signatures:
            found.update(self.buckets.get(signature, ()))
        return found


def _junction(read):
    blocks = read.corrected_exons
    return blocks[-2][1], blocks[-1][0]


def _end(read):
    return read.corrected_exons[-1][1]


class Family:
    def __init__(self, read):
        self.junction = _junction(read)
        self.ends = Counter()
        self.starts = Counter()
        self.size = 0
        self.add(read)

    def add(self, read):
        if _junction(read) == self.junction:
            self.ends[_end(read)] += 1
            self.starts[(len(read.corrected_exons), read.corrected_exons[0][0])] += 1
            self.size += 1

    def affinity(self, read):
        if _junction(read) != self.junction:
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
        for key, count in sorted(self.fragments.items()):
            self.fragment_index.add(key[1], key)
            self.fragment_abundance[key[0]] += min(4, log1p(count))
        self.families = {}
        self.by_junction = defaultdict(set)
        self.tag_counts = Counter()

    def commit(self, key, reads):
        if key not in self.families:
            family = Family(reads[0])
            self.families[key] = family
            self.by_junction[family.junction].add(key)
            self.tag_counts[key[0]] += 1
            reads = reads[1:]
        for read in reads:
            self.families[key].add(read)


def _seed_scores(evidence):
    pairs = sorted((tag, umi) for umi, tags in evidence.proposals.items() for tag in tags)
    scores = evidence.score(pairs)
    by_umi = {}
    for (tag, umi), score in zip(pairs, scores):
        if score >= evidence.best - 12:
            by_umi[umi] = max(score, by_umi.get(umi, -10000))
    rank = sorted(by_umi, key=lambda umi: (-by_umi[umi], umi))
    keep = {umi for umi in rank[:24] if by_umi[umi] >= by_umi[rank[0]] - 5}
    return {key: score for key, score in zip(pairs, scores)
            if key[1] in keep and score >= by_umi[key[1]] - 10}


def _cluster(edges, reads, current):
    """Choose one compatible junction and 3-prime interval for a new family."""
    groups = defaultdict(list)
    for i, score in edges:
        improvement = score - current[i]
        if improvement > 0:
            groups[_junction(reads[i])].append((_end(reads[i]), i, improvement))
    best = 0
    members = ()
    for group in groups.values():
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
                members = tuple(i for _, i, _ in group[left:right+1])
    return best, members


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
        confident = Counter()
        for read, seed in zip(reads, seeds):
            junction = _junction(read)
            for key, score in seed.items():
                if score >= read.evidence.best - 6:
                    seed_sites[junction, key].add(_end(read))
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
        assignments = []
        seed_strength = {}
        for i, (read, seed) in enumerate(zip(reads, seeds)):
            evidence = read.evidence
            junction = _junction(read)
            end = _end(read)
            signatures = set().union(*(_signatures(raw) for raw in evidence.windows))
            candidates = state.fragment_index.lookup(signatures)
            candidates.update(key for key in batch[junction].lookup(signatures)
                              if any(abs(end - site) <= 8 for site in seed_sites[junction, key]))
            compatible = {}
            for key in sorted(state.by_junction.get(junction, ())):
                affinity = state.families[key].affinity(read)
                if affinity is not None:
                    compatible[key] = affinity
            candidates.update(compatible)

            pairs = sorted(key for key in candidates if key not in seed
                           and (evidence.tag_scores[key[0]] >= evidence.best - 19
                                or (key in compatible and evidence.anchor < 12)))
            scores = dict(zip(pairs, evidence.score(pairs)))
            scores.update(seed)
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
                    relative += (4.35 + compatible[key]
                                 + min(1.8, 0.57 * log1p(family.size)))
                elif fragment:
                    relative += min(4.6, 2.05 + 0.66 * log1p(fragment))
                if relative >= -16:
                    ranked.append((relative + tag_prior, key))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            best = ranked[0][0] if ranked else -100
            floor = max(best - 5.9, -12 if evidence.anchor > 7 else -8)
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

        # Open families by how much they improve explanation of this batch.
        # Existing committed families start open, even after a batch gap.
        heap = []
        opening_costs = {}
        for key, neighbors in edges.items():
            cost = 3.55 if key in state.fragments else 4.55
            cost += max(0, -seed_strength[key] - 3.0) * 0.28
            opening_costs[key] = cost
            gain, _ = _cluster(neighbors, reads, current)
            gain -= cost
            if gain > 0:
                heappush(heap, (-gain, key))
        opened = {}
        while heap:
            negative_bound, key = heappop(heap)
            gain, members = _cluster(edges[key], reads, current)
            gain -= opening_costs[key]
            if gain <= 1e-7:
                continue
            if heap and gain < -heap[0][0] - 1e-7:
                heappush(heap, (-gain, key))
                continue
            selected = set(members)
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

        result = defaultdict(list)
        for i, key in enumerate(assignments):
            if key is not None:
                result[key].append(reads[i])
        for key, group in result.items():
            state.commit(key, group)
        return {(tags[tag], umi.decode("ascii")): group for (tag, umi), group in result.items()}
EOF
# line 51
python3 - <<'PY'
p='umi_filtering.py'
s=open(p).read()
s=s.replace('self.fragment_abundance = Counter()', 'self.fragment_abundance = Counter()\n        self.fragments_by_tag = defaultdict(list)')
s=s.replace('self.fragment_index.add(key[1], key)', 'self.fragment_index.add(key[1], key)\n            self.fragments_by_tag[key[0]].append(key)')
s=s.replace('        seed_sites = defaultdict(set)', '        seed_sites = defaultdict(set)\n        local_seeds = defaultdict(set)')
s=s.replace('            score = read.evidence.tag_scores','''            if seed and read.evidence.anchor > 7:
                strongest = max(seed.values())
                local_seeds[junction, _end(read) // 5].update(
                    key for key, score in seed.items() if score >= strongest - 1.5
                )
            score = read.evidence.tag_scores''')
s=s.replace('            candidates.update(compatible)','''            candidates.update(compatible)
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
                                                 for site in seed_sites.get((junction, key), ())))''')
s=s.replace('4.35 + compatible[key]', '7.4 + compatible[key]')
s=s.replace('min(4.6, 2.05 + 0.66 * log1p(fragment))', 'min(9.7, 6.7 + 0.72 * log1p(fragment))')
s=s.replace('floor = max(best - 5.9, -12 if evidence.anchor > 7 else -8)','floor = max(best - 9.4, -13 if evidence.anchor > 5 else -8)')
s=s.replace('cost = 3.55 if key in state.fragments else 4.55','cost = 5.4 if key in state.fragments else 8.05')
s=s.replace('            negative_bound, key = heappop(heap)','            _, key = heappop(heap)').replace('            selected = set(members)\n','')
open(p,'w').write(s)
PY
# line 77
python3 - <<'PY'
p='umi_filtering.py'
s=open(p).read()
s=s.replace('        self.size = 0\n        self.add(read)','        self.size = 0\n        self.history = []\n        self.add(read)')
s=s.replace('    def affinity(self, read):','''    def remember(self, reads):
        for read in reads:
            evidence = read.evidence
            if evidence.anchor >= 5 and len(self.history) < 6:
                self.history.append(evidence.snapshot())

    def affinity(self, read):''')
s=s.replace('        for read in reads:\n            self.families[key].add(read)','        for read in reads:\n            self.families[key].add(read)')
# Store the original memberships after geometry updates.
s=s.replace('    def commit(self, key, reads):\n        if key not in self.families:', '    def commit(self, key, reads):\n        observed = reads\n        if key not in self.families:')
s=s.replace('            self.families[key].add(read)\n\n\ndef _seed_scores','            self.families[key].add(read)\n        self.families[key].remember(observed)\n\n\ndef _seed_scores')
s=s.replace('        seed_strength = {}','        seed_strength = {}\n        refinements = []')
s=s.replace('            ranked = []','''            plausible = sorted(scores, key=lambda key: (-scores[key], key))[:20]
            refinements.append(plausible)
            ranked = []''')
s=s.replace('            state.commit(key, group)\n        return', '''            pass
        result = self._refine_committed(state, result, reads, refinements)
        for key, group in result.items():
            state.commit(key, group)
        return''').replace('        for key, group in result.items():\n            pass\n','')
s += '''
    def _refine_committed(self, state, result, reads, refinements):
        alternatives = {read.read_id: keys for read, keys in zip(reads, refinements)}
        published = {}
        for key, group in result.items():
            family = state.families.get(key)
            if family is None or not family.history or key in state.fragments:
                published[key] = group
                continue
            candidates = sorted({candidate for read in group for candidate in alternatives[read.read_id]
                                 if candidate not in result and candidate not in state.families
                                 and candidate not in published
                                 and (candidate[0] == key[0] or candidate[1] == key[1]
                                      or candidate in state.fragments)})
            if not candidates:
                published[key] = group
                continue
            candidates.insert(0, key)
            observations = family.history + [read.evidence for read in group if read.evidence.anchor >= 5]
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
            if best != 0 and totals[best] >= totals[0] + 1.65:
                del state.families[key]
                state.families[revised] = family
                nearby = state.by_junction[family.junction]
                nearby.remove(key)
                nearby.add(revised)
                state.tag_counts[key[0]] -= 1
                state.tag_counts[revised[0]] += 1
                published[revised] = group
            else:
                published[key] = group
        return published
'''
open(p,'w').write(s)
p='caller.py'
s=open(p).read()
s=s.replace('    def score(self, pairs):','''    def snapshot(self):
        snapshot = Evidence.__new__(Evidence)
        for name in ("seq", "q", "profiles", "tail", "best", "low", "high"):
            setattr(snapshot, name, getattr(self, name))
        return snapshot

    def score(self, pairs):''')
open(p,'w').write(s)
PY
# line 97
python3 - <<'PY'
p='spatial_align.c'
s=open(p).read()
s=s.replace('    *anchor_quality = best_link + best_tail;','''    *anchor_quality = best_link + best_tail;
    int starts[630], ends[630], pairs = 0;
    int low = WIDTH - 1, high = 0;
    for (int start = 0; start < 42; ++start) {
        for (int j = start + 11; j <= start + 25; ++j) {
            if (link[start][j] >= best_link - 14) {
                starts[pairs] = start;
                ends[pairs++] = j;
                if (j < low) low = j;
                if (j > high) high = j;
            }
        }
    }
    high = high + 17 < WIDTH ? high + 17 : WIDTH - 1;''')
s=s.replace('''        for (int start = 0; start < 42; ++start) {
            for (int j = start + 11; j <= start + 25; ++j) {
                if (link[start][j] >= best_link - 14)
                    out[j] = max2(out[j], row[start] + link[start][j]);
            }
        }
        forward(out, tag + 8, 6, 0, WIDTH - 1, 0, emit, ins);''','''        for (int pair = 0; pair < pairs; ++pair) {
            int start = starts[pair], j = ends[pair];
            out[j] = max2(out[j], row[start] + link[start][j]);
        }
        forward(out, tag + 8, 6, low, high, 0, emit, ins);''')
open(p,'w').write(s)
p='umi_filtering.py'
s=open(p).read()
s=s.replace('        self.buckets = defaultdict(set)','        self.buckets = defaultdict(set)\n        self.keys = defaultdict(set)')
s=s.replace('''        for signature in _signatures(umi):
            self.buckets[signature].add(value)''','''        if umi not in self.keys:
            for signature in _signatures(umi):
                self.buckets[signature].add(umi)
        self.keys[umi].add(value)''')
s=s.replace('        return found\n\n\ndef _junction','        return {key for umi in found for key in self.keys[umi]}\n\n\ndef _junction')
s=s.replace('        self.ends = Counter()', '        self.first_junction = None\n        self.ends = Counter()')
s=s.replace('''        if _junction(read) == self.junction:
            self.ends[_end(read)] += 1
            self.starts[(len(read.corrected_exons), read.corrected_exons[0][0])] += 1
            self.size += 1''','''        blocks = read.corrected_exons
        if len(blocks) == 3:
            self.first_junction = blocks[0][1], blocks[1][0]
        self.ends[_end(read)] += 1
        self.starts[(len(blocks), blocks[0][0])] += 1
        self.size += 1''')
s=s.replace('''        if _junction(read) != self.junction:
            return None
        end = _end(read)''','''        if _junction(read) != self.junction:
            return None
        blocks = read.corrected_exons
        if len(blocks) == 3 and self.first_junction not in (None, (blocks[0][1], blocks[1][0])):
            return None
        end = _end(read)''')
s=s.replace('''    best = 0
    members = ()
    for group in groups.values():
        group.sort()''','''    best = 0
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
        members = ()
        group.sort()''')
s=s.replace('    return best, members\n\n\nclass Filter', '        return best, members\n\n\nclass Filter')
a=s.index('def _end_cluster(group):\n')+len('def _end_cluster(group):\n')
b=s.index('\n\n\nclass Filter',a)
s=s[:a]+'\n'.join(line[4:] for line in s[a:b].splitlines())+s[b:]
s=s.replace('''                                 and (candidate[0] == key[0] or candidate[1] == key[1]
                                      or candidate in state.fragments)''','')
s=s.replace('totals[best] >= totals[0] + 1.65','totals[best] >= totals[0] + 2.25')
open(p,'w').write(s)
PY
# line 101
python3 - <<'PY'
p='umi_filtering.py'
s=open(p).read()
s=s.replace('        self.junction = _junction(read)\n', '        self.junction = _junction(read)\n        self.region = self.junction, _end(read) // 8\n')
s=s.replace('        self.by_junction = defaultdict(set)', '        self.by_region = defaultdict(set)\n        self.family_index = UmiIndex()')
s=s.replace('    def commit(self, key, reads):','''    def nearby(self, read):
        junction = _junction(read)
        end = _end(read)
        return set().union(*(self.by_region.get((junction, bucket), ())
                             for bucket in range((end - 8) // 8, (end + 8) // 8 + 1)))

    def register(self, key, family):
        self.families[key] = family
        self.by_region[family.region].add(key)
        self.family_index.add(key[1], key)
        self.tag_counts[key[0]] += 1

    def commit(self, key, reads):''')
s=s.replace('''            self.families[key] = family
            self.by_junction[family.junction].add(key)
            self.tag_counts[key[0]] += 1''','''            self.register(key, family)''')
s=s.replace('        current = []\n','        current = []\n        floors = []\n')
s=s.replace('''            for key in sorted(state.by_junction.get(junction, ())):''','''            nearby = state.nearby(read)
            if len(nearby) > 140:
                nearby.intersection_update(state.family_index.lookup(signatures) | candidates | seed.keys())
            for key in sorted(nearby):''')
s=s.replace('            current.append(floor)\n','            floors.append(floor)\n            current.append(floor)\n')
s=s.replace('''        # Open families by how much they improve explanation of this batch.''','''        established = defaultdict(list)
        for i, key in enumerate(assignments):
            if key is not None:
                established[key].append((i, current[i]))
        for neighbors in established.values():
            if len(neighbors) > 1:
                _, kept = _cluster(neighbors, reads, floors)
                kept = set(kept)
                for i, score in neighbors:
                    if i not in kept:
                        current[i] = floors[i]
                        assignments[i] = None

        # Open families by how much they improve explanation of this batch.''')
s=s.replace('''        result = defaultdict(list)
        for i, key in enumerate(assignments):''','''        self._rescue_geometry(state, reads, assignments, opened)
        result = defaultdict(list)
        for i, key in enumerate(assignments):''')
s=s.replace('''                state.families[revised] = family
                nearby = state.by_junction[family.junction]
                nearby.remove(key)
                nearby.add(revised)
                state.tag_counts[key[0]] -= 1
                state.tag_counts[revised[0]] += 1''','''                state.by_region[family.region].remove(key)
                state.tag_counts[key[0]] -= 1
                state.register(revised, family)''')
s=s.replace('''    def _refine_committed(self, state, result, reads, refinements):''','''    def _rescue_geometry(self, state, reads, assignments, opened):
        # When the front end picks the insert window, the tag cassette is
        # unavailable. Only use a uniquely close mapped family in that case.
        uncertain = [i for i, read in enumerate(reads)
                     if assignments[i] is None and read.evidence.anchor < 1]
        if not uncertain:
            return
        local = defaultdict(set)
        for key, family in opened.items():
            local[family.region].add(key)
        for i in uncertain:
            read = reads[i]
            junction = _junction(read)
            end = _end(read)
            nearby = state.nearby(read)
            for bucket in range((end - 8) // 8, (end + 8) // 8 + 1):
                nearby.update(local.get((junction, bucket), ()))
            matches = []
            for key in sorted(nearby):
                family = opened.get(key) or state.families[key]
                affinity = family.affinity(read)
                if affinity is not None:
                    matches.append((affinity, key))
            matches.sort(reverse=True)
            if matches and matches[0][0] >= 1.25:
                if len(matches) == 1 or matches[0][0] > matches[1][0] + 0.85:
                    assignments[i] = matches[0][1]
                    if assignments[i] in opened:
                        opened[assignments[i]].add(read)

    def _refine_committed(self, state, result, reads, refinements):''')
open(p,'w').write(s)
PY
# line 107
python3 - <<'PY'
p='caller.py'
s=open(p).read()
s=s.replace('''            candidates = np.flatnonzero((column >= cutoff) & (self.tag_scores >= self.best - 11))
            for umi in options:
                record = proposals.setdefault(umi, set())
                record.update(int(k) for k in candidates)''','''            candidates = np.flatnonzero((column >= cutoff) & (self.tag_scores >= self.best - 11))
            if len(candidates) > 24:
                order = np.argsort(-column[candidates], kind="stable")
                candidates = candidates[order[:24]]
            tag_ids = tuple(map(int, candidates))
            for umi in options:
                proposals.setdefault(umi, set()).update(tag_ids)''')
open(p,'w').write(s)
p='umi_filtering.py'
s=open(p).read()
s=s.replace('from collections import Counter, defaultdict','from collections import Counter, defaultdict\nfrom copy import copy')
s=s.replace('''    keep = {umi for umi in rank[:24] if by_umi[umi] >= by_umi[rank[0]] - 5}
    return {key: score for key, score in zip(pairs, scores)
            if key[1] in keep and score >= by_umi[key[1]] - 10}''','''    keep = {umi for umi in rank[:24] if by_umi[umi] >= by_umi[rank[0]] - 5}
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
    return result''')
s=s.replace('        self.families = {}','''        self.fragment_priors = {}
        for (tag, umi), count in self.fragments.items():
            density = log1p(len(self.fragments_by_tag[tag]) / 16)
            prior = min(9.7, 6.7 + 0.72 * log1p(count)) - 0.75 * density
            if count <= 3:
                neighbor = max(self.fragments.get((tag, umi[:i] + bytes((base,)) + umi[i+1:]), 0)
                               for i in range(9) for base in b"ACGT" if base != umi[i])
                if neighbor >= 5 * count:
                    prior -= min(2.5, 0.55 * log1p(neighbor / count))
            self.fragment_priors[tag, umi] = prior
        self.families = {}''')
s=s.replace('relative += min(9.7, 6.7 + 0.72 * log1p(fragment))','relative += state.fragment_priors[key]')
s=s.replace('''        local = defaultdict(set)
        for key, family in opened.items():
            local[family.region].add(key)''','''        local = defaultdict(set)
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
            geometry[key].add(read)''')
s=s.replace('family = opened.get(key) or state.families[key]', 'family = geometry.get(key) or state.families[key]')
s=s.replace('''                    if assignments[i] in opened:
                        opened[assignments[i]].add(read)''','''                    key = assignments[i]
                    if key not in geometry:
                        family = copy(state.families[key])
                        family.ends = family.ends.copy()
                        family.starts = family.starts.copy()
                        geometry[key] = family
                    geometry[key].add(read)''')
s=s.replace('self._rescue_geometry(state, reads, assignments, opened)','self._rescue_geometry(state, reads, assignments)').replace('def _rescue_geometry(self, state, reads, assignments, opened):','def _rescue_geometry(self, state, reads, assignments):')
open(p,'w').write(s)
PY
# line 111
python3 - <<'PY'
p='spatial_align.c'
s=open(p).read()
start=s.index('    float emit[4][WIDTH], ins[WIDTH], row[WIDTH];',s.index('void spatial_score'))
s=s[:start]+'''    float emit[4][WIDTH], ins[WIDTH];
    float cache[128][WIDTH];
    unsigned int saved[128] = {0};
    emissions(seq, q, emit, ins);
    for (int k = 0; k < count; ++k) {
        const float *profile = profiles + WIDTH * tags[k];
        const char *umi = umis + 9 * k;
        unsigned int key = 1;
        for (int i = 0; i < 9; ++i)
            key = (key << 2) | base(umi[i]);
        unsigned int slot = (key * 2654435761u) >> 25;
        float *row = cache[slot];
        if (saved[slot] != key) {
            saved[slot] = key;
            memcpy(row + low, tail + low, (high - low + 1) * sizeof(float));
            for (int i = 8; i >= 0; --i) {
                float *match = emit[base(umi[i])];
                float diagonal = row[high];
                row[high] -= 3.45f;
                for (int j = high-1; j >= low; --j) {
                    float previous = row[j];
                    row[j] = max2(diagonal + match[j],
                                  max2(previous - 3.45f, row[j+1] + ins[j]));
                    diagonal = previous;
                }
            }
        }
        float best = NEG;
        for (int j = low; j <= high - 4; ++j)
            best = max2(best, row[j] + profile[j]);
        scores[k] = best;
    }
}
'''
open(p,'w').write(s)
PY
# line 120
python3 - <<'PY'
p='umi_filtering.py'
s=open(p).read()
a=s.index('def _end_cluster(group):')
b=s.index('\n\n\nclass Filter',a)
s=s[:a]+'''def _end_cluster(group):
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
'''.rstrip()+s[b:]
s=s.replace('for i, score in neighbors:\n                    if i not in kept:', 'for i, _ in neighbors:\n                    if i not in kept:')
a=s.index('            candidates = sorted({candidate for read in group')
b=s.index('            totals = [0.0] * len(candidates)',a)
s=s[:a]+'''            # Reconsider only the key for the new reads. Earlier outputs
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
'''+s[b:]
open(p,'w').write(s)
PY
