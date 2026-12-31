"""Control 4: Strong-competent classical baseline filter."""
import math
from collections import defaultdict
from families import UMIFilter


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.gene_history = defaultdict(dict)

    @staticmethod
    def _iso_sig(exons):
        juncs = tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))
        return (exons[-1][1], juncs)

    @staticmethod
    def _compat(sig1, sig2):
        end1, j1 = sig1
        end2, j2 = sig2
        if abs(end1 - end2) > 10:
            return False
        k = min(len(j1), len(j2))
        return j1[-k:] == j2[-k:]

    def _construct_umi_dict(self, molecule_list):
        sr_dict = {(t, u): c for t, u, c in self.short_reads}
        fstarts = self.fragment_starts or {}
        hist = self.gene_history[self.gene]
        sr_by_tag = defaultdict(list)
        for (t, u), c in sr_dict.items():
            sr_by_tag[t].append((u, c))

        prelim = []
        for m in molecule_list:
            top_tags, umi, umi_q, l_len, lsc = m.evidence
            if lsc < -2.0:
                continue
            best_key = None
            best_sc = -1e9
            best_t_sc = top_tags[0][0]
            for t_sc, tag in top_tags:
                if t_sc < best_t_sc - 3.0:
                    break
                sc = t_sc
                if (tag, umi) in hist:
                    sc += 2.5
                elif (tag, umi) in sr_dict:
                    sc += 1.5 + 0.3 * math.log1p(sr_dict[(tag, umi)])
                if sc > best_sc:
                    best_sc = sc
                    best_key = (tag, umi)
                for u2, c2 in sr_by_tag.get(tag, ()):
                    if _hamming(umi, u2) == 1:
                        sc2 = t_sc - 1.2 + 1.2 + 0.25 * math.log1p(c2)
                        if (tag, u2) in hist:
                            sc2 += 1.8
                        if sc2 > best_sc:
                            best_sc = sc2
                            best_key = (tag, u2)
            if best_key is not None:
                prelim.append((best_key, m, self._iso_sig(m.corrected_exons)))

        by_key = defaultdict(list)
        for key, m, sig in prelim:
            by_key[key].append((m, sig))

        out = defaultdict(list)
        for key, items in by_key.items():
            if key in hist:
                ref_sig = hist[key]
                kept = [m for m, sig in items if self._compat(sig, ref_sig)]
            else:
                clusters = []
                for m, sig in items:
                    placed = False
                    for cl in clusters:
                        if self._compat(sig, cl[0][1]):
                            cl.append((m, sig))
                            placed = True
                            break
                    if not placed:
                        clusters.append([(m, sig)])
                clusters.sort(key=lambda cl: -len(cl))
                kept = [m for m, _ in clusters[0]]
                end_p = clusters[0][0][1][0]
                if key in fstarts and len(kept) == 1:
                    d = end_p - fstarts[key]
                    if d < 18 or d > 218:
                        kept = []
                if kept:
                    hist[key] = clusters[0][0][1]
            if kept:
                out[key].extend(kept)
        return {k: sorted(v, key=lambda m: m.read_id) for k, v in out.items()}
