"""Blind calibration solvers v2: faster & sharper indel-aware Bayes vs StrongBaseline vs Naive."""
import math
import sys
from collections import defaultdict, Counter

sys.path.insert(0, "/env")
from anchors import BarcodeDetector
from families import UMIFilter

BASES = "ACGT"
NON_T = "ACG"
PRIMER = BarcodeDetector.PCR_PRIMER
LINKER = BarcodeDetector.LINKER
TAIL = "T" * 30


def fix_umi_alphabet(u: str) -> str:
    if len(u) < 9:
        u = (u + "AAAAAAAAA")[:9]
    else:
        u = u[:9]
    c = list(u)
    for i in range(7):
        if c[i] not in "ACGT":
            c[i] = "A"
    for i in (7, 8):
        if c[i] not in "ACG":
            c[i] = "A"
    return "".join(c)


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


# =====================================================================
# CONTROL 3: Decoupled / Naive
# =====================================================================
class NaiveCaller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        left_start = max(0, start - 8)
        left = seq[left_start:start]
        right = seq[end + 1 : end + 7]
        umi_raw = seq[end + 7 : end + 16]
        best_tag = None
        best_d = 99
        for tag in self.barcode_indexer.seq_list:
            d = 0
            for a, b in zip(right, tag[8:]):
                if a != b:
                    d += 1
            d += abs(len(right) - 6)
            if len(left) > 0:
                l_ref = tag[8 - len(left) : 8]
                for a, b in zip(left, l_ref):
                    if a != b:
                        d += 1
            else:
                d += 4
            if d < best_d:
                best_d = d
                best_tag = tag
        return (best_tag, fix_umi_alphabet(umi_raw), best_d)


class NaiveFilter(UMIFilter):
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
                    if v not in parent and hamming(u, v) == 1 and counts[u] >= 2 * counts[v]:
                        parent[v] = u
            for u, m in items:
                out[(tag, parent[u])].append(m)
        return {k: sorted(v, key=lambda m: m.read_id) for k, v in out.items()}


# =====================================================================
# CONTROL 4: Strong-Competent Classical Baseline
# (Quality-aware ungapped linker+tag matching, short-read snapping, splice-guarded
#  1-base UMI merging, historical+intra-batch majority chimera filtering,
#  AND coarse fragment_starts [20, 215] range check — WITHOUT indel DP or gene d_pref!)
# =====================================================================
def find_linker_pos(seq: str, q: list, hint_start: int):
    best_s = -1e9
    best_pos = hint_start
    best_end = hint_start + 17
    L = len(LINKER)
    n = len(seq)
    for pos in range(0, min(56, n - L + 1)):
        sc = 0.0
        for i in range(L):
            if seq[pos + i] == LINKER[i]:
                sc += 1.0 + 0.05 * q[pos + i]
            else:
                sc -= 1.0 + 0.04 * (q[pos + i] - 5)
        if sc > best_s:
            best_s = sc
            best_pos = pos
            best_end = pos + L - 1
    return best_pos, best_end, best_s


class StrongBaselineCaller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.wl = list(barcode_list)

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le, lsc = find_linker_pos(seq, q, start)
        if lsc < 4.0:
            ls, le = start, end
        l_len = min(8, ls)
        left_s = seq[ls - l_len : ls]
        left_q = q[ls - l_len : ls]
        right_s = seq[le + 1 : le + 7]
        right_q = q[le + 1 : le + 7]
        umi_s = seq[le + 7 : le + 16]
        umi_q = q[le + 7 : le + 16]

        tag_scores = []
        for tag in self.wl:
            sc = 0.0
            for i in range(min(6, len(right_s))):
                if right_s[i] == tag[8 + i]:
                    sc += 0.2
                else:
                    sc -= 0.4 + 0.12 * (right_q[i] - 5)
            ref_l = tag[8 - l_len : 8]
            for i in range(l_len):
                if left_s[i] == ref_l[i]:
                    sc += 0.2
                else:
                    sc -= 0.4 + 0.12 * (left_q[i] - 5)
            tag_scores.append((sc, tag))
        tag_scores.sort(key=lambda x: (-x[0], x[1]))
        return (tag_scores[:6], fix_umi_alphabet(umi_s), tuple(umi_q), l_len, lsc)


class StrongBaselineFilter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.gene_history = defaultdict(dict)

    @staticmethod
    def _iso_sig(exons):
        juncs = tuple((exons[i][1], exons[i+1][0]) for i in range(len(exons) - 1))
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
                    if hamming(umi, u2) == 1:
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
                # Coarse fragment_starts range check only (no per-gene d_pref!)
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


# =====================================================================
# INDEPENDENT NEAR-OPTIMAL BAYESIAN SOLVER v2 (Role B blind calibration)
# Fast quality+indel DP for linker, right+UMI joint edit alignment against
# SR/committed/batch UMIs, gene-level d_pref EM, cross-batch chimera rejection
# =====================================================================
def _sub_ll(ob, rb, oq):
    if ob == rb:
        return 0.0 if oq >= 9 else -2.5
    return -2.2 - 0.14 * (oq - 5) if oq <= 16 else -4.8


def align_banded(obs: str, obs_q: list, ref: str, allow_prefix_clip: bool = False):
    """Fast banded DP (band=2) aligning ref to obs with quality-aware indels."""
    m = len(ref)
    n = len(obs)
    if not allow_prefix_clip and abs(m - n) > 2:
        return -15.0
    NEG = -1e9
    dp = [NEG] * (n + 1)
    dp[0] = 0.0
    for j in range(1, min(n + 1, 3)):
        dp[j] = dp[j - 1] + (-2.3 if obs_q[j - 1] <= 15 else -5.0)

    for i in range(1, m + 1):
        rb = ref[i - 1]
        ndp = [NEG] * (n + 1)
        if allow_prefix_clip:
            ndp[0] = 0.0
            j_lo, j_hi = 1, n
        else:
            ndp[0] = dp[0] - 2.7
            j_lo = max(1, i - 2)
            j_hi = min(n, i + 2)
        for j in range(j_lo, j_hi + 1):
            ob = obs[j - 1]
            oq = obs_q[j - 1]
            s1 = dp[j - 1] + _sub_ll(ob, rb, oq)
            s2 = dp[j] - 2.7
            s3 = ndp[j - 1] + (-2.3 if oq <= 15 else -5.0)
            ndp[j] = s1 if (s1 >= s2 and s1 >= s3) else (s2 if s2 >= s3 else s3)
        dp = ndp
    return dp[n]


def align_linker_fast(seq: str, q: list, hint_s: int, hint_e: int):
    """Fast exact check near hint, fallback to semi-global DP if needed."""
    L = len(LINKER)
    n = min(len(seq), 68)
    # Quick ungapped scan first
    best_sc = -1e9
    best_s = hint_s
    for p in range(0, max(1, n - L + 1)):
        mm = 0
        sc = 0.0
        for i in range(L):
            if seq[p + i] == LINKER[i]:
                sc += 1.0
            else:
                mm += 1
                sc -= 1.4
        if sc > best_sc:
            best_sc = sc
            best_s = p
    if best_sc >= 14.5:  # <= 1 mismatch ungapped!
        return best_s, best_s + L - 1, best_sc

    # Full semi-global DP only when linker has indels or >=2 mismatches
    NEG = -1e9
    dp_sc = [[NEG] * (n + 1) for _ in range(L + 1)]
    dp_st = [[0] * (n + 1) for _ in range(L + 1)]
    for j in range(n + 1):
        dp_sc[0][j] = 0.0
        dp_st[0][j] = j
    for i in range(1, L + 1):
        rb = LINKER[i - 1]
        psc, pst = dp_sc[i - 1], dp_st[i - 1]
        csc, cst = dp_sc[i], dp_st[i]
        for j in range(1, n + 1):
            ob, oq = seq[j - 1], q[j - 1]
            m_sc = psc[j - 1] + (1.0 if ob == rb else (-2.6 if oq > 16 else -1.1 - 0.08 * (oq - 5)))
            d_sc = psc[j] - 1.9
            i_sc = csc[j - 1] + (-1.6 if oq <= 15 else -3.8)
            if m_sc >= d_sc and m_sc >= i_sc:
                csc[j], cst[j] = m_sc, pst[j - 1]
            elif d_sc >= i_sc:
                csc[j], cst[j] = d_sc, pst[j]
            else:
                csc[j], cst[j] = i_sc, cst[j - 1]
    best_sc = NEG
    bs, be = hint_s, hint_e
    for j in range(12, n + 1):
        if dp_sc[L][j] > best_sc:
            best_sc = dp_sc[L][j]
            be = j - 1
            bs = dp_st[L][j]
    return bs, be, best_sc


def find_tail_start(seq: str, q: list, r_start: int):
    n = len(seq)
    best_pos = min(n, r_start + 15)
    best_sc = -1e9
    lo = max(r_start + 11, 0)
    hi = min(n - 10, r_start + 20)
    for p in range(lo, hi + 1):
        sc = 0.0
        w = min(18, n - p)
        for k in range(w):
            if seq[p + k] == "T":
                sc += 1.0
            else:
                sc -= 1.4 if q[p + k] > 15 else 0.65
        if p >= 2:
            sc += 1.3 if seq[p - 1] != "T" else -1.6
            sc += 1.1 if seq[p - 2] != "T" else -1.4
        sc -= 0.12 * abs(p - (r_start + 15))
        if sc > best_sc:
            best_sc = sc
            best_pos = p
    return best_pos


def best_umi_from_seg(seg: str, seg_q: list):
    """Return top valid 9bp UMI decoded directly from observed seg (handles 8/9/10bp)."""
    n = len(seg)
    if n == 9:
        u = fix_umi_alphabet(seg)
        pen = 0.0
        for idx in (7, 8):
            if seg[idx] == "T":
                pen -= 1.8 if seg_q[idx] <= 16 else 3.8
        return u, pen
    elif n == 10:
        best_u, best_p = None, -1e9
        for drop in range(10):
            u_raw = seg[:drop] + seg[drop + 1:]
            p = -1.2 if seg_q[drop] <= 15 else -4.0
            for idx in (7, 8):
                if u_raw[idx] == "T":
                    p -= 2.2
            if p > best_p:
                best_p = p
                best_u = fix_umi_alphabet(u_raw)
        return best_u, best_p
    elif n == 8:
        # Insert A at best position (preferring not breaking non-T end)
        best_u = fix_umi_alphabet(seg + "A")
        return best_u, -2.5
    return fix_umi_alphabet(seg), -4.5


class BayesCaller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.wl = list(barcode_list)
        self.unique_rights = sorted(set(t[8:] for t in self.wl))
        self.unique_lefts = sorted(set(t[:8] for t in self.wl))

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le, lsc = align_linker_fast(seq, q, start, end)
        if lsc < 2.0:
            ls, le = start, end

        r_start = le + 1
        tail_pos = find_tail_start(seq, q, r_start)

        # Score right segments (exact 6bp fast path + 5/7bp indel check)
        obs_r6 = seq[r_start : r_start + 6]
        obs_rq6 = q[r_start : r_start + 6]
        right_scores = {}
        best_r_end = {}
        for rseg in self.unique_rights:
            # Fast ungapped check
            if obs_r6 == rseg:
                sc = sum(0.0 if oq >= 9 else -2.5 for oq in obs_rq6)
                right_scores[rseg] = sc
                best_r_end[rseg] = r_start + 6
            else:
                best_s = -1e9
                best_rl = 6
                for rl in (6, 5, 7):
                    if r_start + rl > len(seq):
                        continue
                    sc = align_banded(seq[r_start : r_start + rl], q[r_start : r_start + rl], rseg, False)
                    if sc > best_s:
                        best_s = sc
                        best_rl = rl
                right_scores[rseg] = best_s
                best_r_end[rseg] = r_start + best_rl

        # Score left segments
        l_len = min(8, ls)
        left_obs = seq[ls - l_len : ls]
        left_q = q[ls - l_len : ls]
        clipped = (ls <= 9)
        left_scores = {}
        if l_len == 0:
            for lseg in self.unique_lefts:
                left_scores[lseg] = 0.0
        else:
            for lseg in self.unique_lefts:
                if not clipped and left_obs == lseg:
                    left_scores[lseg] = sum(0.0 if oq >= 9 else -2.5 for oq in left_q)
                elif clipped and left_obs == lseg[8 - l_len:]:
                    left_scores[lseg] = sum(0.0 if oq >= 9 else -2.5 for oq in left_q)
                else:
                    sc = align_banded(left_obs, left_q, lseg, allow_prefix_clip=clipped)
                    if not clipped:
                        if ls >= 9:
                            sc9 = align_banded(seq[ls - 9 : ls], q[ls - 9 : ls], lseg, False)
                            if sc9 > sc:
                                sc = sc9
                        if ls >= 7:
                            sc7 = align_banded(seq[ls - 7 : ls], q[ls - 7 : ls], lseg, False)
                            if sc7 > sc:
                                sc = sc7
                    left_scores[lseg] = sc

        tag_ll = [(left_scores[t[:8]] + right_scores[t[8:]], t) for t in self.wl]
        tag_ll.sort(key=lambda x: (-x[0], x[1]))
        top_ll = tag_ll[0][0]
        kept_tags = [(sc - top_ll, tag) for sc, tag in tag_ll if sc >= top_ll - 7.5][:16]

        best_r = kept_tags[0][1][8:]
        u_start = best_r_end[best_r]
        u_end = tail_pos
        if u_end - u_start < 7 or u_end - u_start > 11:
            u_end = min(len(seq), u_start + 9)
        umi_seg = seq[u_start:u_end]
        umi_q = tuple(q[u_start:u_end])
        top_u, top_u_ll = best_umi_from_seg(umi_seg, umi_q)
        return (kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc)


class BayesFilter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.state = {}

    @staticmethod
    def _iso_key(exons):
        juncs = tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))
        return (exons[-1][1], juncs)

    @staticmethod
    def _compat(iso1, iso2, tol=10):
        e1, j1 = iso1
        e2, j2 = iso2
        if abs(e1 - e2) > tol:
            return False
        k = min(len(j1), len(j2))
        return j1[-k:] == j2[-k:]

    def _get_gene_state(self):
        g = self.gene
        if g not in self.state:
            sr_dict = {(t, u): c for t, u, c in self.short_reads}
            sr_by_tag = defaultdict(list)
            sr_tag_mass = defaultdict(float)
            for (t, u), c in sr_dict.items():
                sr_by_tag[t].append((u, c))
                sr_tag_mass[t] += math.log1p(c)
            self.state[g] = {
                "sr_dict": sr_dict,
                "sr_by_tag": sr_by_tag,
                "sr_tag_mass": sr_tag_mass,
                "fstarts": dict(self.fragment_starts) if self.fragment_starts else {},
                "committed": {},
                "d_samples": [],
                "d_pref": None,
                "tag_counts": defaultdict(int),
            }
        return self.state[g]

    @staticmethod
    def _score_umi_vs_obs(umi_seg, umi_q, target_u):
        # Fast exact/1-sub path when len == 9, plus banded DP for indels!
        if len(umi_seg) == 9:
            diffs = 0
            ll_seq = 0.0
            for a, b, oq in zip(umi_seg, target_u, umi_q):
                if a != b:
                    diffs += 1
                    ll_seq += _sub_ll(a, b, oq)
                elif oq < 9:
                    ll_seq -= 2.5
            # Account for pre-sequencing 1-base PCR UMI error (high-q mismatch -> -3.4 instead of -4.8)
            if diffs == 1:
                ll_pcr = -3.3
                if ll_pcr > ll_seq:
                    ll_seq = ll_pcr
            if diffs <= 2:
                return ll_seq
            # Check if 1-indel + 1-indel shifted it
            return align_banded(umi_seg, umi_q, target_u, False)
        return align_banded(umi_seg, umi_q, target_u, False)

    def _estimate_d_pref(self, st, batch_prelim):
        fstarts = st["fstarts"]
        if not fstarts:
            return None
        samples = list(st["d_samples"])
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if len(kept_tags) == 1 or (len(kept_tags) >= 2 and kept_tags[1][0] < -3.0):
                tag = kept_tags[0][1]
                if (tag, top_u) in fstarts and len(umi_seg) == 9:
                    d = m.corrected_exons[-1][1] - fstarts[(tag, top_u)]
                    if 20 <= d <= 215:
                        samples.append(d)
        if len(samples) < 4:
            return st["d_pref"]
        samples.sort()
        best_cnt = -1
        best_med = samples[len(samples) // 2]
        for i, v in enumerate(samples):
            j = i
            while j < len(samples) and samples[j] <= v + 28:
                j += 1
            if j - i > best_cnt:
                best_cnt = j - i
                best_med = samples[(i + j) // 2]
        st["d_pref"] = best_med
        return best_med

    def _fstart_ll(self, st, key, end_pos):
        fstarts = st["fstarts"]
        d_pref = st["d_pref"]
        if not fstarts or key not in fstarts:
            return 0.0
        d = end_pos - fstarts[key]
        if d < 18 or d > 218:
            return -6.0
        if d_pref is None:
            return 0.5
        z = (d - d_pref) / 14.5
        p_gauss = 0.88 * math.exp(-0.5 * z * z) / (14.5 * 2.5066)
        p_unif = 0.12 / 185.0
        p_null = 1.0 / 260.0
        return math.log((p_gauss + p_unif) / p_null)

    def _construct_umi_dict(self, molecule_list):
        st = self._get_gene_state()
        sr_dict = st["sr_dict"]
        sr_by_tag = st["sr_by_tag"]
        sr_tag_mass = st["sr_tag_mass"]
        fstarts = st["fstarts"]
        committed = st["committed"]

        batch_prelim = []
        for m in molecule_list:
            kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc = m.evidence
            batch_prelim.append((m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc))
        d_pref = self._estimate_d_pref(st, batch_prelim)

        comm_by_tag = defaultdict(list)
        for (t, u) in committed:
            comm_by_tag[t].append(u)

        # Build batch UMI pool per tag from clean 9bp reads (helps recover indel reads in same batch!)
        batch_umis_by_tag = defaultdict(Counter)
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if kept_tags and len(umi_seg) == 9 and top_u_ll >= -0.5:
                batch_umis_by_tag[kept_tags[0][1]][top_u] += 1

        read_assignments = []
        for m, kept_tags, top_u, top_u_ll, umi_seg, umi_q, lsc in batch_prelim:
            if lsc < -1.0 or not kept_tags:
                continue
            iso = self._iso_key(m.corrected_exons)
            end_pos = iso[0]

            cand_scores = {}
            for t_ll, tag in kept_tags:
                tag_prior = 0.28 * math.log1p(sr_tag_mass.get(tag, 0.0) + 2.5 * st["tag_counts"].get(tag, 0))
                u_pool = {top_u}
                # Include ALL committed UMIs for this tag (typically <= 20!)
                for cu in comm_by_tag.get(tag, ()):
                    u_pool.add(cu)
                # Include SR UMIs for this tag (filter cheaply by 3-mer or len when large)
                sr_list = sr_by_tag.get(tag, ())
                if len(sr_list) <= 40:
                    for su, _ in sr_list:
                        u_pool.add(su)
                else:
                    # Quick prefix/middle/suffix filter
                    s0, s1, s2 = umi_seg[:3], umi_seg[3:6], umi_seg[-3:]
                    for su, _ in sr_list:
                        if su[:3] == s0 or su[3:6] == s1 or su[-3:] == s2 or hamming(top_u, su) <= 2:
                            u_pool.add(su)
                # Include batch UMIs for this tag
                for bu, bcnt in batch_umis_by_tag.get(tag, {}).items():
                    if bcnt >= 2 or len(umi_seg) != 9:
                        u_pool.add(bu)

                for u in u_pool:
                    ull = self._score_umi_vs_obs(umi_seg, umi_q, u)
                    if ull < -7.5:
                        continue
                    key = (tag, u)
                    prior = tag_prior
                    comm_compat = None
                    if key in committed:
                        cinfo = committed[key]
                        med_end = sorted(cinfo["ends"])[len(cinfo["ends"]) // 2]
                        ok = abs(end_pos - med_end) <= 10 and any(
                            self._compat(iso, (med_end, cj), tol=10) for cj in cinfo["juncs"]
                        )
                        comm_compat = ok
                        if ok:
                            prior += 3.2 + 0.45 * math.log1p(cinfo["count"])
                        else:
                            # Cassette matches committed donor -> keep key so recombinant check rejects it!
                            prior += 1.8
                    elif key in sr_dict:
                        prior += 1.6 + 0.35 * math.log1p(sr_dict[key])
                    elif batch_umis_by_tag[tag].get(u, 0) >= 2:
                        prior += 1.2 + 0.3 * math.log1p(batch_umis_by_tag[tag][u])

                    fs_ll = self._fstart_ll(st, key, end_pos)
                    seq_sc = t_ll + ull
                    tot_sc = seq_sc + prior + 0.30 * max(-2.0, fs_ll)
                    cand_scores[key] = (tot_sc, seq_sc, fs_ll, comm_compat)

            if not cand_scores:
                continue
            ranked = sorted(cand_scores.items(), key=lambda x: (-x[1][0], x[0]))
            best_key, (best_tot, best_seq, best_fs, best_cc) = ranked[0]
            read_assignments.append((m, best_key, best_tot, best_seq, best_fs, best_cc, iso))

        by_key = defaultdict(list)
        for rec in read_assignments:
            by_key[rec[1]].append(rec)

        # Merge compatible Hamming-1 singleton errors in same tag
        keys_by_tag = defaultdict(list)
        for k in by_key:
            keys_by_tag[k[0]].append(k)

        merged_into = {}
        for tag, tkeys in keys_by_tag.items():
            def key_strength(k):
                return (1 if k in committed else 0, len(by_key[k]), sr_dict.get(k, 0), k[1])
            tkeys.sort(key=key_strength, reverse=True)
            for k in tkeys:
                if k in committed or len(by_key[k]) >= 2 or sr_dict.get(k, 0) >= 4:
                    continue
                rec = by_key[k][0]
                iso = rec[6]
                best_p = None
                best_ps = -1e9
                for p in tkeys:
                    if p == k or p in merged_into:
                        continue
                    if hamming(k[1], p[1]) != 1:
                        continue
                    p_iso = by_key[p][0][6]
                    if not self._compat(iso, p_iso, tol=10):
                        continue
                    p_str = (2.5 if p in committed else 0.0) + len(by_key[p]) + (1.5 if sr_dict.get(p, 0) >= 2 else 0.0)
                    k_str = len(by_key[k]) + (1.5 if sr_dict.get(k, 0) >= 2 else 0.0)
                    if p_str > k_str and p_str > best_ps:
                        best_ps = p_str
                        best_p = p
                if best_p is not None:
                    merged_into[k] = best_p

        final_groups = defaultdict(list)
        for k, recs in by_key.items():
            final_groups[merged_into.get(k, k)].extend(recs)

        out = {}
        for key, recs in final_groups.items():
            if key in committed:
                cinfo = committed[key]
                med_end = sorted(cinfo["ends"])[len(cinfo["ends"]) // 2]
                kept = []
                for rec in recs:
                    m, _, _, _, fs_ll, _, iso = rec
                    if abs(iso[0] - med_end) <= 10 and any(self._compat(iso, (med_end, cj), tol=10) for cj in cinfo["juncs"]):
                        kept.append(rec)
                if kept:
                    out[key] = [r[0] for r in kept]
                    for r in kept:
                        cinfo["ends"].append(r[6][0])
                        cinfo["juncs"].add(r[6][1])
                        cinfo["count"] += 1
                    st["tag_counts"][key[0]] += len(kept)
            else:
                clusters = []
                for rec in recs:
                    iso = rec[6]
                    placed = False
                    for cl in clusters:
                        if self._compat(iso, cl[0][6], tol=10):
                            cl.append(rec)
                            placed = True
                            break
                    if not placed:
                        clusters.append([rec])

                def cl_score(cl):
                    mean_end = sum(r[6][0] for r in cl) / len(cl)
                    fs = self._fstart_ll(st, key, mean_end)
                    return len(cl) * 1.6 + fs * 1.3

                clusters.sort(key=cl_score, reverse=True)
                best_cl = clusters[0]
                mean_end = sum(r[6][0] for r in best_cl) / len(best_cl)
                fs = self._fstart_ll(st, key, mean_end)

                reject = False
                if key in fstarts:
                    d = mean_end - fstarts[key]
                    if (d < 18 or d > 218) and len(best_cl) <= 2:
                        reject = True
                    elif d_pref is not None and len(best_cl) == 1:
                        # Only reject strongly discordant singletons (avoid rejecting mild broad outliers!)
                        if abs(d - d_pref) > 58:
                            reject = True
                    elif d_pref is not None and len(best_cl) == 2:
                        if abs(d - d_pref) > 78:
                            reject = True
                if not reject:
                    if len(best_cl) == 1 and key not in sr_dict and best_cl[0][3] < -6.5:
                        reject = True

                if not reject:
                    out[key] = [r[0] for r in best_cl]
                    committed[key] = {
                        "ends": [r[6][0] for r in best_cl],
                        "juncs": set(r[6][1] for r in best_cl),
                        "count": len(best_cl),
                    }
                    st["tag_counts"][key[0]] += len(best_cl)
                    if key in fstarts:
                        d = mean_end - fstarts[key]
                        if 20 <= d <= 215:
                            st["d_samples"].append(d)

        return {k: sorted(v, key=lambda m: m.read_id) for k, v in out.items()}
