"""Control 3: Naive decoupled baseline (uses anchors.py outputs directly, exact-key grouping)."""
from anchors import BarcodeDetector
from families import UMIFilter


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


class Caller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        if hits:
            best_tag = hits[0][0]
        else:
            left = seq[max(0, start - 8):start].rjust(8, "A")
            right = seq[end + 1:end + 7].ljust(6, "A")
            cand = left + right
            best_tag = min(self.barcode_indexer.seq_list, key=lambda t: _hamming(t, cand))

        u_start = end + 7
        raw_umi = seq[u_start:u_start + 9]
        if len(raw_umi) < 9:
            raw_umi = raw_umi.ljust(9, "A")
        u = list(raw_umi[:9])
        if u[7] == "T":
            u[7] = "A"
        if u[8] == "T":
            u[8] = "A"
        return (best_tag, "".join(u))


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        groups = {}
        for m in molecule_list:
            key = m.evidence
            groups.setdefault(key, []).append(m)
        return groups
