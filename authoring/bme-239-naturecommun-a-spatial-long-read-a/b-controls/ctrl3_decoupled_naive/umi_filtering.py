"""Control 3: Decoupled / naive Hamming-1 UMI merge ignoring recombinants and fragment_starts."""
from collections import defaultdict, Counter
from families import UMIFilter


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        by_tag = defaultdict(list)
        for m in molecule_list:
            tag, umi, dist = m.evidence
            if tag is not None and dist <= 4:
                by_tag[tag].append((umi, m))
        out = defaultdict(list)
        for tag, items in by_tag.items():
            counts = Counter(u for u, _ in items)
            umis = sorted(counts.keys(), key=lambda u: (-counts[u], u))
            parent = {}
            for u in umis:
                if u in parent:
                    continue
                parent[u] = u
                for v in umis:
                    if v not in parent and _hamming(u, v) == 1 and counts[u] >= 2 * counts[v]:
                        parent[v] = u
            for u, m in items:
                out[(tag, parent[u])].append(m)
        return {k: sorted(v, key=lambda m: m.read_id) for k, v in out.items()}
