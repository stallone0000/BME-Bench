"""Control 3: Decoupled / naive fixed-offset Hamming caller."""
from anchors import BarcodeDetector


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


class Caller(BarcodeDetector):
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
        return (best_tag, _fix_umi(umi_raw), best_d)
