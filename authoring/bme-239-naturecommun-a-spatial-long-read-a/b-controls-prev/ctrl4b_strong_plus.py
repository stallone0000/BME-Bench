"""Control 4B: Very strong heuristic baseline (exact-UMI truncation rescue + quality-weighted barcode edit + UMI-tools directional clustering).
Tests whether a strong heuristic WITHOUT joint Pair-HMM + exon-aware clustering + indel-tolerant UMI MSA can sneak past.
"""
from collections import Counter, defaultdict
from Bio import Align
from anchors import BarcodeDetector
from families import UMIFilter

_ALIGNER = Align.PairwiseAligner(mode="local", match_score=2, mismatch_score=-2, gap_score=-2)


def _edit_dist(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > 3:
        return abs(la - lb) + 4
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _qweighted_hamming(obs: str, oq: list[int], ref: str) -> float:
    sc = 0.0
    for c, qv, r in zip(obs, oq, ref):
        if c != r:
            sc += 0.25 if qv <= 8 else (1.0 if qv <= 16 else 3.0)
    return sc


def _find_linker(seq: str):
    alns = _ALIGNER.align(seq[:75], BarcodeDetector.LINKER)
    if len(alns) == 0 or alns.score < 10:
        return 29, 46
    x, y = alns[0].coordinates
    s = max(0, int(x[0]) - int(y[0]))
    e = min(len(seq) - 1, int(x[-1]) - 1 + (len(BarcodeDetector.LINKER) - int(y[-1])))
    return s, e


def _find_polyt_start_clean(seq: str, u_start: int) -> int:
    n = len(seq)
    best_pos = min(n, u_start + 9)
    best_sc = -1e9
    for pos in range(max(u_start + 6, 0), min(n - 10, u_start + 13)):
        win = seq[pos:pos + 20]
        t_cnt = win.count("T")
        nt = (1 if seq[pos - 1] != "T" else -2) + (1 if seq[pos - 2] != "T" else -2)
        len_pen = -1.5 * abs((pos - u_start) - 9)
        sc = t_cnt + 2.0 * nt + len_pen
        if sc > best_sc:
            best_sc = sc
            best_pos = pos
    return best_pos


def _repair_umi(raw_u: str, raw_q: list[int]) -> tuple[str, list[int]]:
    if len(raw_u) == 0:
        return "AAAAAAAAA", [5] * 9
    u = list(raw_u)
    q = list(raw_q)
    while len(u) > 9:
        idx = min(range(len(q)), key=lambda i: (q[i], i))
        u.pop(idx)
        q.pop(idx)
    while len(u) < 9:
        u.append("A")
        q.append(5)
    if u[7] == "T":
        u[7] = "A"
    if u[8] == "T":
        u[8] = "A"
    return "".join(u), q


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        wl = self.barcode_indexer.seq_list
        self._wl = wl
        self._u_left = sorted({t[:8] for t in wl})
        self._u_right = sorted({t[8:] for t in wl})
        self._l_idx = {s: i for i, s in enumerate(self._u_left)}
        self._r_idx = {s: i for i, s in enumerate(self._u_right)}
        self._tag_lr = [(t, self._l_idx[t[:8]], self._r_idx[t[8:]]) for t in wl]

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le = _find_linker(seq)
        obs_l = seq[max(0, ls - 8):ls]
        obs_lq = q[max(0, ls - 8):ls]
        r_best_d = [99.0] * len(self._u_right)
        r_best_len = [6] * len(self._u_right)
        for idx, br in enumerate(self._u_right):
            # Quality-weighted Hamming for len=6, edit distance for len=5,7
            obs6 = seq[le + 1:le + 7]
            q6 = q[le + 1:le + 7]
            bd = _qweighted_hamming(obs6, q6, br) if len(obs6) == 6 else 6.0
            blen = 6
            for rl in (5, 7):
                d = float(_edit_dist(seq[le + 1:le + 1 + rl], br)) + 0.6
                if d < bd:
                    bd, blen = d, rl
            r_best_d[idx] = bd
            r_best_len[idx] = blen

        nl = len(obs_l)
        if nl == 0:
            l_scores = [0.0] * len(self._u_left)
        elif nl >= 8:
            ol, olq = obs_l[-8:], obs_lq[-8:]
            l_scores = [min(_qweighted_hamming(ol, olq, bl), float(_edit_dist(ol, bl)) + 0.8)
                        for bl in self._u_left]
        else:
            l_scores = [_qweighted_hamming(obs_l, obs_lq, bl[8 - nl:]) for bl in self._u_left]

        scored = sorted(
            ((l_scores[li] + r_best_d[ri], t, ri) for t, li, ri in self._tag_lr),
            key=lambda x: (x[0], x[1]),
        )
        best_sc, best_tag, best_ri = scored[0]
        # Store tied/near-tied tags (for truncation rescue!)
        ambig = [t for sc, t, _ in scored[:8] if sc <= best_sc + 0.5]
        u_start = le + 1 + r_best_len[best_ri]
        u_end = _find_polyt_start_clean(seq, u_start)
        umi, uq = _repair_umi(seq[u_start:u_end], q[u_start:u_end])
        return (best_tag, ambig, umi, uq)


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        # Pass 1: confident reads (len(ambig) == 1) build UMI -> tag lookup for truncation rescue
        umi_to_tags = defaultdict(Counter)
        for m in molecule_list:
            best_tag, ambig, umi, uq = m.evidence
            if len(ambig) == 1:
                umi_to_tags[umi][best_tag] += 1

        # Pass 2: rescue ambiguous/truncated reads by exact UMI match among their ambig tags
        by_tag = defaultdict(list)
        for m in molecule_list:
            best_tag, ambig, umi, uq = m.evidence
            chosen = best_tag
            if len(ambig) > 1 and umi in umi_to_tags:
                cand_counts = [(umi_to_tags[umi].get(t, 0), t) for t in ambig]
                top_c, top_t = max(cand_counts, key=lambda x: (x[0], x[1]))
                if top_c > 0:
                    chosen = top_t
            by_tag[chosen].append((m, umi, uq))

        # Pass 3: UMI-tools directional clustering per barcode
        result = {}
        for tag, items in by_tag.items():
            counts = Counter(u for _, u, _ in items)
            sorted_umis = sorted(counts.keys(), key=lambda u: (-counts[u], u))
            parent = {}
            clusters = {}
            for u in sorted_umis:
                attached = None
                for head in clusters.keys():
                    d = _edit_dist(u, head)
                    if d <= 1 or (d == 2 and counts[head] >= 2 * counts[u] + 1):
                        attached = head
                        break
                if attached is not None:
                    parent[u] = attached
                else:
                    parent[u] = u
                    clusters[u] = []
            for m, u, uq in items:
                clusters[parent[u]].append((m, u, uq))

            for head, members in clusters.items():
                cons = []
                for pos in range(9):
                    bc = defaultdict(float)
                    for _, u, uq in members:
                        c = u[pos]
                        if pos >= 7 and c == "T":
                            continue
                        bc[c] += float(uq[pos])
                    cons.append(max(bc.items(), key=lambda kv: (kv[1], -ord(kv[0])))[0] if bc else "A")
                final_umi = "".join(cons)
                key = (tag, final_umi)
                ms = sorted((m for m, _, _ in members), key=lambda x: x.read_id)
                if key in result:
                    result[key] = sorted(result[key] + ms, key=lambda x: x.read_id)
                else:
                    result[key] = ms
        return result
