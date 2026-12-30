"""Control 4: Genuinely strong, bug-free classical baseline.
- Re-aligns linker accurately via Bio.Align (does not trust (29,46) fallback)
- Locates right-BC end and poly-T start cleanly (aligning best right-BC + non-T UMI tail boundary)
- Scores ALL whitelisted tags via semi-global edit distance (handles left truncation)
- Quality-aware UMI length repair (8bp/10bp -> 9bp)
- UMI-tools directional clustering (edit distance <= 1, plus <= 2 if high depth) per barcode
- Quality-weighted majority-vote UMI consensus per cluster
What it lacks vs a true joint BME solver:
- Exact CONTRACT.md quality-distribution Pair-HMM (9..23 vs 5..16 vs 5..15)
- Gene-wide cross-barcode truncation rescue & Hamming-1 spot correction via UMI+exons
- Exon-structure-aware splitting/merging
- Indel-tolerant multi-read UMI MSA consensus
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


def _find_linker(seq: str):
    alns = _ALIGNER.align(seq[:75], BarcodeDetector.LINKER)
    if len(alns) == 0 or alns.score < 10:
        return 29, 46
    x, y = alns[0].coordinates
    s = max(0, int(x[0]) - int(y[0]))
    e = min(len(seq) - 1, int(x[-1]) - 1 + (len(BarcodeDetector.LINKER) - int(y[-1])))
    return s, e


def _find_polyt_start_clean(seq: str, u_start: int) -> int:
    """Find poly-T start near u_start + 9 (searching [u_start+7 .. u_start+12])."""
    n = len(seq)
    best_pos = min(n, u_start + 9)
    best_sc = -1e9
    for pos in range(max(u_start + 6, 0), min(n - 10, u_start + 13)):
        # Score T fraction in [pos : pos+20] and non-T at pos-1, pos-2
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
        # Score right barcodes over possible right_bc lengths 5, 6, 7
        r_best_d = [99] * len(self._u_right)
        r_best_len = [6] * len(self._u_right)
        for idx, br in enumerate(self._u_right):
            bd, blen = 99, 6
            for rl in (6, 5, 7):
                obs_r = seq[le + 1:le + 1 + rl]
                d = _edit_dist(obs_r, br)
                # Tiny tie-break preference for rl == 6
                if d < bd or (d == bd and rl == 6):
                    bd, blen = d, rl
            r_best_d[idx] = bd
            r_best_len[idx] = blen

        nl = len(obs_l)
        if nl == 0:
            l_scores = [0] * len(self._u_left)
        elif nl >= 8:
            ol = obs_l[-8:]
            l_scores = [_edit_dist(ol, bl) for bl in self._u_left]
        else:
            l_scores = [_edit_dist(obs_l, bl[8 - nl:]) for bl in self._u_left]

        best_entry = min(self._tag_lr, key=lambda x: (l_scores[x[1]] + r_best_d[x[2]], x[0]))
        best_tag = best_entry[0]
        u_start = le + 1 + r_best_len[best_entry[2]]
        u_end = _find_polyt_start_clean(seq, u_start)
        raw_u = seq[u_start:u_end]
        raw_q = q[u_start:u_end]
        umi, uq = _repair_umi(raw_u, raw_q)
        return (best_tag, umi, uq)


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        by_tag = defaultdict(list)
        for m in molecule_list:
            tag, umi, uq = m.evidence
            by_tag[tag].append((m, umi, uq))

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
                    if not bc:
                        cons.append("A")
                    else:
                        cons.append(max(bc.items(), key=lambda kv: (kv[1], -ord(kv[0])))[0])
                final_umi = "".join(cons)
                key = (tag, final_umi)
                ms = sorted((m for m, _, _ in members), key=lambda x: x.read_id)
                if key in result:
                    result[key] = sorted(result[key] + ms, key=lambda x: x.read_id)
                else:
                    result[key] = ms
        return result
