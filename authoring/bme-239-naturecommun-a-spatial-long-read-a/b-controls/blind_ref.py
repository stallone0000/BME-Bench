"""Independent blind reference solver built strictly from CONTRACT.md.
Used ONLY for Role B calibration of the 12 hidden regimes before unblinding.
"""
import ctypes
import math
import os
from collections import defaultdict
from anchors import BarcodeDetector
from families import UMIFilter

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libblind_dp.so")
_LIB = ctypes.CDLL(_LIB_PATH)

_LIB.align_linker.argtypes = [
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
_LIB.align_linker.restype = ctypes.c_float

_LIB.score_left_prefix_free.argtypes = [
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int,
]
_LIB.score_left_prefix_free.restype = ctypes.c_float

_LIB.score_right_prefix.argtypes = [
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
]
_LIB.score_right_prefix.restype = None

_LIB.score_umi_vs_cand.argtypes = [
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_char_p,
]
_LIB.score_umi_vs_cand.restype = ctypes.c_float

_LIB.pair_umi_logodds.argtypes = [
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
]
_LIB.pair_umi_logodds.restype = ctypes.c_float

_LINKER_B = BarcodeDetector.LINKER.encode("ascii")
_PRIMER_TAIL = BarcodeDetector.PCR_PRIMER[-12:]


def _score_polyt_starts(seq: str, q: list[int], min_pos: int, max_pos: int) -> dict[int, float]:
    """Quality-aware score for poly-T tail starting at each pos in [min_pos, max_pos]."""
    n = len(seq)
    scores = {}
    for pos in range(min_pos, min(max_pos + 1, n - 8)):
        # Look at window of 24 bases after pos (mostly T's, with q>=17 non-T strongly penalized)
        win_len = min(24, n - pos)
        sc = 0.0
        for k in range(win_len):
            c = seq[pos + k]
            qk = q[pos + k]
            if c == "T":
                sc += 1.0 if qk >= 9 else 0.1
            else:
                if qk >= 17:
                    sc -= 3.0
                elif qk >= 9:
                    sc -= 1.2
                else:
                    sc -= 0.2
        # Bonus if base right before pos is non-T (last UMI base MUST be A/C/G!)
        if pos >= 2:
            for prev_idx in (pos - 1, pos - 2):
                cp = seq[prev_idx]
                qp = q[prev_idx]
                if cp != "T":
                    sc += 1.2 if qp >= 9 else 0.2
                else:
                    sc -= 3.5 if qp >= 17 else 0.8
        scores[pos] = sc
    return scores


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        wl = self.barcode_indexer.seq_list
        self._wl = wl
        self._left_unique = sorted({t[:8] for t in wl})
        self._right_unique = sorted({t[8:] for t in wl})
        self._left_idx = {s: i for i, s in enumerate(self._left_unique)}
        self._right_idx = {s: i for i, s in enumerate(self._right_unique)}
        self._left_pats = [(_PRIMER_TAIL + s).encode("ascii") for s in self._left_unique]
        self._right_pats = [s.encode("ascii") for s in self._right_unique]
        self._tag_lr = [(self._left_idx[t[:8]], self._right_idx[t[8:]]) for t in wl]

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        seq_b = seq.encode("ascii")
        n = len(seq)
        q_arr = (ctypes.c_int * n)(*q)

        # 1. Quality-aware linker alignment in seq[:75]
        ls_c = ctypes.c_int(0)
        le_c = ctypes.c_int(0)
        l_n = min(75, n)
        l_score = _LIB.align_linker(seq_b, q_arr, l_n, _LINKER_B, 18,
                                    ctypes.byref(ls_c), ctypes.byref(le_c))
        ls = ls_c.value
        le = le_c.value

        # 2. Score all unique left segments against seq[max(0, ls-20):ls]
        l_win_s = max(0, ls - 20)
        l_win_len = ls - l_win_s
        l_seq_b = seq_b[l_win_s:ls]
        l_q_ptr = ctypes.cast(ctypes.addressof(q_arr) + l_win_s * ctypes.sizeof(ctypes.c_int),
                              ctypes.POINTER(ctypes.c_int))
        left_scores = [0.0] * len(self._left_unique)
        if l_win_len > 0:
            for i, pat in enumerate(self._left_pats):
                left_scores[i] = float(_LIB.score_left_prefix_free(l_seq_b, l_q_ptr, l_win_len, pat, len(pat)))

        # 3. Score all unique right segments starting at le, jointly with poly-T start
        r_max = min(11, n - le)
        r_seq_b = seq_b[le:le + r_max]
        r_q_ptr = ctypes.cast(ctypes.addressof(q_arr) + le * ctypes.sizeof(ctypes.c_int),
                              ctypes.POINTER(ctypes.c_int))
        out_buf = (ctypes.c_float * (r_max + 1))()

        pt_scores = _score_polyt_starts(seq, q, le + 10, min(n - 9, le + 24))
        # Penalty for UMI length deviation from 9 (indel penalty)
        def umi_len_pen(ulen: int) -> float:
            d = abs(ulen - 9)
            if d == 0:
                return 0.0
            if d == 1:
                return -2.4
            if d == 2:
                return -5.2
            return -10.0 * d

        right_scores = [-1e9] * len(self._right_unique)
        right_best_us = [le + 6] * len(self._right_unique)
        right_best_ue = [le + 15] * len(self._right_unique)

        # Normalize score by number of emitted bases in right_bc + umi?
        # Wait: score_right_prefix sums emission log-probs over j bases!
        # To compare different j (u_start), subtract neutral per-base constant lp_m = log(0.955/15) ≈ -2.754!
        base_norm = math.log(0.955 / 15.0)
        for i, pat in enumerate(self._right_pats):
            _LIB.score_right_prefix(r_seq_b, r_q_ptr, r_max, pat, 6, out_buf)
            best_sc = -1e9
            best_us = le + 6
            best_ue = le + 15
            for rlen in range(max(3, 4), min(r_max, 9) + 1):
                us = le + rlen
                rs = float(out_buf[rlen]) - rlen * base_norm
                for ulen in range(7, 12):
                    ue = us + ulen
                    if ue in pt_scores:
                        tot = rs + 0.55 * pt_scores[ue] + umi_len_pen(ulen)
                        if tot > best_sc:
                            best_sc = tot
                            best_us = us
                            best_ue = ue
            right_scores[i] = best_sc
            right_best_us[i] = best_us
            right_best_ue[i] = best_ue

        # 4. Combine left + right scores for all whitelisted tags
        tag_lls = []
        best_ll = -1e9
        best_ridx = 0
        for t_idx, (li, ri) in enumerate(self._tag_lr):
            ll = left_scores[li] + right_scores[ri]
            tag_lls.append(ll)
            if ll > best_ll:
                best_ll = ll
                best_ridx = ri

        # Keep top candidate tags within 14 nats of best (capped at 12)
        cands = [(t_idx, ll - best_ll) for t_idx, ll in enumerate(tag_lls) if ll >= best_ll - 14.0]
        cands.sort(key=lambda x: (-x[1], x[0]))
        cands = cands[:16]

        us = right_best_us[best_ridx]
        ue = right_best_ue[best_ridx]
        obs_umi = seq[us:ue]
        obs_q = q[us:ue]
        if len(obs_umi) < 5 or len(obs_umi) > 14:
            us = min(n - 9, le + 6)
            ue = us + 9
            obs_umi = seq[us:ue]
            obs_q = q[us:ue]

        return (self._wl, cands, obs_umi, obs_q, l_score, ls)


def _exon_logodds(b1: tuple, b2: tuple) -> float:
    """Log-odds compatibility of two reads' exon blocks coming from the same latent molecule."""
    n1, n2 = len(b1), len(b2)
    if n1 == n2:
        # Internal splice junctions MUST match exactly
        for k in range(n1 - 1):
            if b1[k][1] != b2[k][1] or b1[k + 1][0] != b2[k + 1][0]:
                return -18.0
        s1, e1 = b1[0][0], b1[-1][1]
        s2, e2 = b2[0][0], b2[-1][1]
        ds = abs(s1 - s2)
        de = abs(e1 - e2)
        if ds <= 8 and de <= 8:
            # Both ends within +-4 jitter (difference up to 8!)
            return 3.0
        if ds <= 8 or de <= 8:
            # One end jitter, other end shortened substantially
            return 0.6
        # Check if one read is nested inside the other (both ends shortened on same read)
        if (s1 <= s2 + 8 and e2 <= e1 + 8) or (s2 <= s1 + 8 and e1 <= e2 + 8):
            return -1.5
        # Opposite ends shortened
        return -4.0
    else:
        # 3-exon vs 2-exon: ensure 2-exon is a valid shortened subset of 3-exon
        if n1 == 3 and n2 == 2:
            big, small = b1, b2
        elif n1 == 2 and n2 == 3:
            big, small = b2, b1
        else:
            return -18.0
        # Case A: dropped first exon -> small matches big[1], big[2]
        if small[0][1] == big[1][1] and small[1][0] == big[2][0]:
            if small[0][0] >= big[1][0] - 8 and small[1][1] <= big[2][1] + 8:
                if abs(small[1][1] - big[2][1]) <= 8:
                    return 1.2
                return -2.5
            return -14.0
        # Case B: dropped last exon -> small matches big[0], big[1]
        if small[0][1] == big[0][1] and small[1][0] == big[1][0]:
            if small[0][0] >= big[0][0] - 8 and small[1][1] <= big[1][1] + 8:
                if abs(small[0][0] - big[0][0]) <= 8:
                    return 1.2
                return -2.5
            return -14.0
        return -18.0


def _consensus_umi(obs_list: list[tuple[bytes, object, int]]) -> str:
    """Exact quality-aware valid 9bp UMI consensus via candidate seeding + coordinate ascent."""
    # Generate initial 9bp seed(s) from observations
    seeds = set()
    for ub, uq_arr, ulen in obs_list[:12]:
        u = list(ub.decode("ascii"))
        q = [uq_arr[i] for i in range(ulen)]
        while len(u) > 9:
            # Drop lowest quality base (preferring q <= 15)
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
        seeds.add("".join(u))

    def eval_cand(cand_b: bytes) -> float:
        tot = 0.0
        for ub, uq_arr, ulen in obs_list:
            tot += float(_LIB.score_umi_vs_cand(ub, uq_arr, ulen, cand_b))
        return tot

    best_u = None
    best_sc = -1e18
    for s in sorted(seeds):
        sc = eval_cand(s.encode("ascii"))
        if sc > best_sc:
            best_sc = sc
            best_u = s

    # Coordinate ascent over all 9 positions (2 passes)
    cur = list(best_u)
    cur_sc = best_sc
    for _ in range(2):
        improved = False
        for pos in range(9):
            alphabet = ("A", "C", "G", "T") if pos < 7 else ("A", "C", "G")
            orig = cur[pos]
            best_c = orig
            for c in alphabet:
                if c == orig:
                    continue
                cur[pos] = c
                sc = eval_cand("".join(cur).encode("ascii"))
                if sc > cur_sc + 1e-6:
                    cur_sc = sc
                    best_c = c
                    improved = True
            cur[pos] = best_c
        if not improved:
            break
    return "".join(cur)


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        if not molecule_list:
            return {}
        wl = molecule_list[0].evidence[0]
        n = len(molecule_list)

        # Pre-encode observed UMIs and build tag-candidate posting lists
        umi_bytes = []
        umi_qarrs = []
        umi_lens = []
        tag_dicts = []
        tag_to_reads = defaultdict(list)
        spot_prior_cnt = defaultdict(float)

        for idx, m in enumerate(molecule_list):
            _, cands, obs_u, obs_q, l_score, ls = m.evidence
            ub = obs_u.encode("ascii")
            ul = len(ub)
            qa = (ctypes.c_int * ul)(*obs_q)
            umi_bytes.append(ub)
            umi_qarrs.append(qa)
            umi_lens.append(ul)
            td = dict(cands)
            tag_dicts.append(td)
            for t_idx, rel_ll in cands:
                if rel_ll >= -9.0:
                    tag_to_reads[t_idx].append(idx)
            if len(cands) == 1 or (len(cands) >= 2 and cands[0][1] - cands[1][1] >= 4.0):
                spot_prior_cnt[cands[0][0]] += 1.0

        # Candidate pairwise edges: only pairs sharing a plausible tag AND sharing a 2-mer or similar UMI
        # Build inverted index by (tag_idx, 3-mer) for fast candidate generation
        pair_set = set()
        for t_idx, r_list in tag_to_reads.items():
            # Candidate pair generation: use 2-mer index if bucket is large (never misses 2-error 9bp UMI!)
            if len(r_list) <= 60:
                for a_i in range(len(r_list)):
                    i = r_list[a_i]
                    for b_i in range(a_i + 1, len(r_list)):
                        j = r_list[b_i]
                        pair_set.add((i, j) if i < j else (j, i))
            else:
                kmer_buckets = defaultdict(list)
                for idx in r_list:
                    us = molecule_list[idx].evidence[2]
                    seen_k = set()
                    for p in range(max(0, len(us) - 2)):
                        km = us[p:p + 3]
                        if km not in seen_k:
                            seen_k.add(km)
                            kmer_buckets[km].append(idx)
                for bucket in kmer_buckets.values():
                    for a_i in range(len(bucket)):
                        i = bucket[a_i]
                        for b_i in range(a_i + 1, len(bucket)):
                            j = bucket[b_i]
                            pair_set.add((i, j) if i < j else (j, i))

        # Score candidate edges
        edges = []
        for i, j in pair_set:
            # Tag penalty: max shared relative LL
            td_i = tag_dicts[i]
            td_j = tag_dicts[j]
            best_tag_pen = -1e9
            for t_idx, lli in td_i.items():
                if t_idx in td_j:
                    s = lli + td_j[t_idx]
                    if s > best_tag_pen:
                        best_tag_pen = s
            if best_tag_pen < -9.5:
                continue

            ex_sc = _exon_logodds(molecule_list[i].corrected_exons, molecule_list[j].corrected_exons)
            if ex_sc <= -12.0:
                continue

            umi_sc = float(_LIB.pair_umi_logodds(
                umi_bytes[i], umi_qarrs[i], umi_lens[i],
                umi_bytes[j], umi_qarrs[j], umi_lens[j],
            ))
            # Prior threshold: allow 2-error replicates when tag & exons agree
            tot = umi_sc + best_tag_pen + ex_sc
            if tot >= 2.2:
                edges.append((tot, i, j))

        edges.sort(key=lambda x: (-x[0], x[1], x[2]))

        # Agglomerative clustering with cluster-level tag & exon verification
        parent = list(range(n))
        clusters = {i: [i] for i in range(n)}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for score, i, j in edges:
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            ci, cj = clusters[ri], clusters[rj]
            # Check cluster-level shared tag consistency
            # Find best common tag across all members of ci + cj
            cand_tags = set(tag_dicts[ci[0]].keys())
            for r in ci[1:] + cj:
                cand_tags &= set(tag_dicts[r].keys())
                if not cand_tags:
                    break
            if not cand_tags:
                continue
            best_c_pen = max(sum(tag_dicts[r][t] for r in ci + cj) for t in cand_tags)
            # Average tag penalty per read must remain reasonable
            if best_c_pen < -6.5 * max(1, len(ci) + len(cj) - 1) or best_c_pen < -11.0:
                continue
            # Check exon compatibility against the cluster's longest (most-exon) representative(s)
            # (two 2-exon reads shortened from opposite sides of a 3-exon molecule ARE both compatible with the 3-exon rep!)
            rep_a = max(ci, key=lambda r: (len(molecule_list[r].corrected_exons), molecule_list[r].span))
            rep_b = max(cj, key=lambda r: (len(molecule_list[r].corrected_exons), molecule_list[r].span))
            if _exon_logodds(molecule_list[rep_a].corrected_exons, molecule_list[rep_b].corrected_exons) <= -12.0:
                continue
            # Also verify UMI compatibility between representatives to avoid transitive chain merges
            u_rep_sc = float(_LIB.pair_umi_logodds(
                umi_bytes[rep_a], umi_qarrs[rep_a], umi_lens[rep_a],
                umi_bytes[rep_b], umi_qarrs[rep_b], umi_lens[rep_b],
            ))
            if u_rep_sc < -2.0:
                continue

            # Merge cj into ci
            if len(ci) < len(cj):
                ri, rj = rj, ri
                ci, cj = cj, ci
            parent[rj] = ri
            ci.extend(cj)
            del clusters[rj]

        # Resolve final (tag, consensus_umi) for each cluster
        out = {}
        for members in clusters.values():
            # Tag selection: sum relative log-likelihoods over all common candidate tags
            # (or union of candidate tags with floor -15.0)
            cand_union = set()
            for r in members:
                cand_union.update(tag_dicts[r].keys())
            best_t = None
            best_t_sc = -1e18
            for t_idx in sorted(cand_union):
                sc = sum(tag_dicts[r].get(t_idx, -15.0) for r in members)
                # Tiny empirical Bayes tie-breaker (log(count + 1) * 0.15)
                sc += 0.15 * math.log(spot_prior_cnt.get(t_idx, 0.0) + 1.0)
                if sc > best_t_sc:
                    best_t_sc = sc
                    best_t = t_idx
            tag_str = wl[best_t]

            obs_list = [(umi_bytes[r], umi_qarrs[r], umi_lens[r]) for r in members]
            umi_str = _consensus_umi(obs_list)
            key = (tag_str, umi_str)
            ms = sorted((molecule_list[r] for r in members), key=lambda x: x.read_id)
            if key in out:
                out[key] = sorted(out[key] + ms, key=lambda x: x.read_id)
            else:
                out[key] = ms
        return out
