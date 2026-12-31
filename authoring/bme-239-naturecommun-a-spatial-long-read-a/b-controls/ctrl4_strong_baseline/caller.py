"""Control 4: Strong-competent classical baseline caller (quality-weighted linker/tag scan)."""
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


def _find_linker_pos(seq: str, q: list, hint_start: int):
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


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.wl = list(barcode_list)

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le, lsc = _find_linker_pos(seq, q, start)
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
        return (tag_scores[:6], _fix_umi(umi_s), tuple(umi_q), l_len, lsc)
