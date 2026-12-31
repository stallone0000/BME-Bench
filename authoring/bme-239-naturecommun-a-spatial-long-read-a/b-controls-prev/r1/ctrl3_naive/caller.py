"""Control 3 (decoupled/static/naive): unweighted fixed-offset slicing without short-read/exon/batch coupling."""
from anchors import BarcodeDetector


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self.tags = list(barcode_list)

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        left_len = min(8, start)
        left_obs = seq[start - left_len:start]
        right_obs = seq[end + 1:end + 7]
        umi_obs = seq[end + 7:end + 16]
        if len(right_obs) < 6 or len(umi_obs) < 9:
            return None
        best_tag = self.tags[0]
        best_m = -1
        for tag in self.tags:
            m = sum(1 for a, b in zip(right_obs, tag[8:]) if a == b)
            if left_len > 0:
                m += sum(1 for a, b in zip(left_obs, tag[8 - left_len:8]) if a == b)
            if m > best_m:
                best_m = m
                best_tag = tag
        u = list(umi_obs)
        for pos in (7, 8):
            if u[pos] == "T":
                u[pos] = "A"
        return (best_tag, "".join(u))
