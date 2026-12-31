# Control 4: Strong competent classical baseline (indel-aware DP alignment + SR matching + directional UMI collapse + within-family recombinant filter)
# Uses quality-weighted semi-global DP alignment for linker & tags, extracts UMI anchored between
# right-tag end and polyT start, uses short_reads catalog + cross-batch memory + directional UMI merge
# + within-family exon consistency filter. Does NOT perform gene-specific fragment_starts mu_g calibration
# or cross-molecule insert-donor sharing detection.
from anchors import BarcodeDetector

LINKER = BarcodeDetector.LINKER


def _q_match(q_val):
    if q_val >= 17:
        return 2.0
    if q_val >= 9:
        return 1.2
    return 0.3


def _q_mismatch(q_val):
    if q_val >= 17:
        return -5.0
    if q_val >= 9:
        return -1.8
    return -0.5


def _q_ins(q_val):
    if q_val >= 16:
        return -5.0
    if q_val >= 9:
        return -2.2
    return -0.8


def _align_linker_dp(seq, q, hint_s):
    """Semi-global quality-weighted DP aligning 18-bp LINKER into seq[lo:hi]."""
    n = len(seq)
    lo = max(0, min(hint_s - 10, 0))
    hi = min(n, max(hint_s + 30, 62))
    sub = seq[lo:hi]
    sq = q[lo:hi]
    L = len(sub)
    M = len(LINKER)
    if L < 10:
        return hint_s, hint_s + 17, -1e9

    # dp[i][j] = best score aligning LINKER[:i] ending at sub[j-1], starting anywhere in sub
    NEG = -1e9
    prev = [0.0] * (L + 1)
    start_prev = list(range(L + 1))

    for i in range(1, M + 1):
        ch = LINKER[i - 1]
        curr = [NEG] * (L + 1)
        start_curr = [0] * (L + 1)
        # Deletion of LINKER[i-1] at j=0
        curr[0] = prev[0] - 2.5
        start_curr[0] = start_prev[0]
        for j in range(1, L + 1):
            qj = sq[j - 1]
            # Match/mismatch
            sc_diag = prev[j - 1] + (_q_match(qj) if sub[j - 1] == ch else _q_mismatch(qj))
            # Deletion from ref (advance i, not j)
            sc_del = prev[j] - 2.5
            # Insertion in read (advance j, not i)
            sc_ins = curr[j - 1] + _q_ins(qj)

            if sc_diag >= sc_del and sc_diag >= sc_ins:
                curr[j] = sc_diag
                start_curr[j] = start_prev[j - 1]
            elif sc_del >= sc_ins:
                curr[j] = sc_del
                start_curr[j] = start_prev[j]
            else:
                curr[j] = sc_ins
                start_curr[j] = start_curr[j - 1]
        prev = curr
        start_prev = start_curr

    best_j = max(range(1, L + 1), key=lambda j: prev[j])
    return lo + start_prev[best_j], lo + best_j - 1, prev[best_j]


def _align_right_dp(sub, sq, ref6):
    """Align 6-bp right tag starting at sub[0] (allowing indels), returning (best_score, end_offset)."""
    L = len(sub)
    M = 6
    NEG = -1e9
    prev = [NEG] * (L + 1)
    prev[0] = 0.0
    for j in range(1, min(3, L + 1)):
        prev[j] = -1.5 * j  # small leading shift penalty

    for i in range(1, M + 1):
        ch = ref6[i - 1]
        curr = [NEG] * (L + 1)
        curr[0] = prev[0] - 2.5
        for j in range(1, L + 1):
            qj = sq[j - 1]
            sc_diag = prev[j - 1] + (_q_match(qj) if sub[j - 1] == ch else _q_mismatch(qj))
            sc_del = prev[j] - 2.5
            sc_ins = curr[j - 1] + _q_ins(qj)
            curr[j] = sc_diag if (sc_diag >= sc_del and sc_diag >= sc_ins) else (sc_del if sc_del >= sc_ins else sc_ins)
        prev = curr

    # Expected end is near index 6 (range 4..min(L, 9))
    lo_j = min(L, 4)
    hi_j = min(L, 9)
    best_j = max(range(lo_j, hi_j + 1), key=lambda j: prev[j])
    return prev[best_j], best_j


def _align_left_dp(sub, sq, ref8):
    """Align suffix of ref8 ending at end of sub (handling prefix clipping & indels)."""
    L = len(sub)
    if L == 0:
        return 0.0
    # Reverse both so we align from linker boundary backwards, allowing free end-gap on ref8 (prefix clip)
    rsub = sub[::-1]
    rsq = sq[::-1]
    rref = ref8[::-1]
    M = 8
    NEG = -1e9
    prev = [NEG] * (L + 1)
    prev[0] = 0.0
    for j in range(1, min(3, L + 1)):
        prev[j] = -1.5 * j

    best_overall = 0.0  # full clip fallback
    for i in range(1, M + 1):
        ch = rref[i - 1]
        curr = [NEG] * (L + 1)
        curr[0] = prev[0] - 2.5
        for j in range(1, L + 1):
            qj = rsq[j - 1]
            sc_diag = prev[j - 1] + (_q_match(qj) if rsub[j - 1] == ch else _q_mismatch(qj))
            sc_del = prev[j] - 2.5
            sc_ins = curr[j - 1] + _q_ins(qj)
            curr[j] = sc_diag if (sc_diag >= sc_del and sc_diag >= sc_ins) else (sc_del if sc_del >= sc_ins else sc_ins)
        prev = curr
        # If read ends at L (clipped at 5' end), can terminate at any ref prefix i
        if prev[L] > best_overall:
            best_overall = prev[L]

    # Unclipped full match ending anywhere in rsub
    best_full = max(prev)
    return max(best_full, best_overall)


def _find_polyt_q(seq, q, start_from):
    """Find start of polyT homopolymer after UMI."""
    n = len(seq)
    best_pos = -1
    best_sc = -1e9
    lo = max(start_from + 6, 0)
    hi = min(n - 12, start_from + 15)
    for pos in range(lo, hi + 1):
        # Score T-richness in [pos : pos+14] and non-T in [pos-2 : pos]
        t_sc = sum(1.0 if seq[k] == 'T' else -1.5 for k in range(pos, min(n, pos + 14)))
        pre_sc = (0.8 if pos >= 1 and seq[pos - 1] != 'T' else -1.2) + (0.8 if pos >= 2 and seq[pos - 2] != 'T' else -1.2)
        sc = t_sc + pre_sc - 0.15 * abs((pos - start_from) - 9)
        if sc > best_sc:
            best_sc = sc
            best_pos = pos
    return best_pos if best_sc > 4.0 else -1


def _extract_umi(seq, q, u_start, polyt_pos):
    """Extract 9-bp UMI between u_start and polyt_pos, trimming low-Q insertion or padding if length != 9."""
    n = len(seq)
    if polyt_pos > u_start and 7 <= (polyt_pos - u_start) <= 11:
        raw = list(seq[u_start:polyt_pos])
        rq = list(q[u_start:polyt_pos])
    else:
        end = min(n, u_start + 9)
        raw = list(seq[u_start:end])
        rq = list(q[u_start:end])

    # If longer than 9 (insertion), drop lowest-quality bases
    while len(raw) > 9:
        idx = min(range(len(raw)), key=lambda i: (rq[i], i))
        raw.pop(idx)
        rq.pop(idx)
    # If shorter than 9 (deletion), pad with next bases or 'A'
    pad_idx = u_start + len(raw)
    while len(raw) < 9:
        if pad_idx < n:
            raw.append(seq[pad_idx])
            rq.append(q[pad_idx])
            pad_idx += 1
        else:
            raw.append("A")
            rq.append(5)

    for pos in (7, 8):
        if raw[pos] == "T":
            raw[pos] = "A"
            rq[pos] = 5
    return "".join(raw), rq


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.wl = list(barcode_list)
        # Pre-group whitelist by right 6-mer to avoid redundant DP
        self.by_right = {}
        for t in self.wl:
            self.by_right.setdefault(t[8:], []).append(t)

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le, lsc = _align_linker_dp(seq, q, start)
        if lsc < 4.0 and polyt < 0:
            return None

        r_sub = seq[le + 1:le + 11]
        r_sq = q[le + 1:le + 11]
        l_sub = seq[max(0, ls - 10):ls]
        l_sq = q[max(0, ls - 10):ls]

        right_scores = {}
        for r6 in self.by_right:
            right_scores[r6] = _align_right_dp(r_sub, r_sq, r6)

        # Keep top right 6-mers within margin to save CPU
        best_r_sc = max(v[0] for v in right_scores.values())
        scored = []
        for r6, tags in self.by_right.items():
            rsc, rend = right_scores[r6]
            if best_r_sc - rsc > 7.0:
                continue
            for tag in tags:
                lsc_t = _align_left_dp(l_sub, l_sq, tag[:8])
                scored.append((rsc + lsc_t, tag, le + 1 + rend))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_tags = [(t, sc) for sc, t, _ in scored[:8]]
        u_start = scored[0][2]
        pt = _find_polyt_q(seq, q, u_start)
        if pt < 0 and polyt > 0 and abs((polyt - u_start) - 9) <= 2:
            pt = polyt
        umi, uq = _extract_umi(seq, q, u_start, pt)
        return (top_tags, umi, uq, ls)
