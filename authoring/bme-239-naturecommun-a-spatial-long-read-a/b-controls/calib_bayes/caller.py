"""Independent Bayesian calibration solver (Caller)."""
from anchors import BarcodeDetector

LINKER = BarcodeDetector.LINKER


def _fix_umi(u: str) -> str:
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


def _sub_ll(ob, rb, oq):
    if ob == rb:
        return 0.0 if oq >= 9 else -2.5
    return -2.2 - 0.14 * (oq - 5) if oq <= 16 else -4.8


def align_banded(obs: str, obs_q, ref: str, allow_prefix_clip: bool = False):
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


def align_linker_fast(seq: str, q, hint_s: int, hint_e: int):
    L = len(LINKER)
    n = min(len(seq), 68)
    best_sc = -1e9
    best_s = hint_s
    for p in range(0, max(1, n - L + 1)):
        sc = 0.0
        for i in range(L):
            sc += 1.0 if seq[p + i] == LINKER[i] else -1.4
        if sc > best_sc:
            best_sc = sc
            best_s = p
    if best_sc >= 14.5:
        return best_s, best_s + L - 1, best_sc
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


def find_tail_start(seq: str, q, r_start: int):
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


def best_umi_from_seg(seg: str, seg_q):
    n = len(seg)
    if n == 9:
        u = _fix_umi(seg)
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
                best_u = _fix_umi(u_raw)
        return best_u, best_p
    elif n == 8:
        return _fix_umi(seg + "A"), -2.5
    return _fix_umi(seg), -4.5


class Caller(BarcodeDetector):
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

        obs_r6 = seq[r_start : r_start + 6]
        obs_rq6 = q[r_start : r_start + 6]
        right_scores = {}
        best_r_end = {}
        for rseg in self.unique_rights:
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
