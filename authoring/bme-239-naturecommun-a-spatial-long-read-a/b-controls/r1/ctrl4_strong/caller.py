"""Control 4 (strong-competent-baseline): quality-weighted tag matching, ±1 shift tolerance, local linker refinement."""
from anchors import BarcodeDetector

LINKER = BarcodeDetector.LINKER


def _best_linker_pos(seq, start_hint):
    n = len(seq)
    best_s = start_hint
    best_m = -1
    lo = max(0, start_hint - 6)
    hi = min(n - 18, start_hint + 6)
    for s in range(lo, hi + 1):
        m = sum(1 for a, b in zip(seq[s:s + 18], LINKER) if a == b)
        if m > best_m:
            best_m = m
            best_s = s
    return best_s, best_s + 17, best_m


def _qscore(obs, target, quals):
    if len(obs) != len(target):
        return -20.0
    s = 0.0
    for a, b, q in zip(obs, target, quals):
        if a == b:
            s += 0.5 + 0.08 * q
        else:
            s -= 1.0 + 0.12 * max(0, q - 8)
    return s


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.tags = list(barcode_list)

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        ls, le, lmatch = _best_linker_pos(seq, start)
        if lmatch < 10:
            for s in range(0, min(55, len(seq) - 18)):
                m = sum(1 for a, b in zip(seq[s:s + 18], LINKER) if a == b)
                if m > lmatch:
                    lmatch = m
                    ls, le = s, s + 17

        if lmatch < 8:
            return {"valid": False}

        left_len = min(8, ls)
        left_obs = seq[ls - left_len:ls]
        left_q = q[ls - left_len:ls]

        r_start = le + 1
        if r_start + 15 > len(seq):
            return {"valid": False}

        tag_scores = []
        for idx, tag in enumerate(self.tags):
            r_best = -1e9
            r_shift = 0
            for sh in (0, -1, 1):
                rs = r_start + sh
                if rs >= 0 and rs + 6 <= len(seq):
                    sc = _qscore(seq[rs:rs + 6], tag[8:], q[rs:rs + 6]) - (1.8 if sh != 0 else 0.0)
                    if sc > r_best:
                        r_best = sc
                        r_shift = sh
            l_best = _qscore(left_obs, tag[8 - left_len:8], left_q) if left_len > 0 else 0.0
            tag_scores.append((r_best + l_best, idx, r_shift))

        tag_scores.sort(reverse=True)
        top = tag_scores[:12]
        best_sh = top[0][2]
        us = r_start + 6 + best_sh
        if us < 0 or us + 9 > len(seq):
            return {"valid": False}
        u = list(seq[us:us + 9])
        for pos in (7, 8):
            if u[pos] == "T":
                u[pos] = "A"
        return {
            "valid": True,
            "left_len": left_len,
            "top_tags": [(self.tags[idx], sc) for sc, idx, _ in top],
            "umi": "".join(u),
            "umi_q": tuple(q[us:us + 9]),
        }
