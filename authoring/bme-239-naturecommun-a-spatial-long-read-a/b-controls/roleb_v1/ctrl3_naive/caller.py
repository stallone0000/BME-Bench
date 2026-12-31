# Control 3: Decoupled naive heuristic (ignores quality, fragment_starts, UMI errors, recombinants)
from anchors import BarcodeDetector

class Caller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        # Naively trust anchors.py start/end and top k-mer hit
        if hits:
            tag = hits[0][0]
        else:
            left = seq[max(0, start - 8):start]
            right = seq[end + 1:end + 7]
            best_tag = None
            best_m = -1
            for t in self.barcode_indexer.seq_list:
                m = 0
                if len(left) == 8:
                    m += sum(1 for a, b in zip(left, t[:8]) if a == b)
                if len(right) == 6:
                    m += sum(1 for a, b in zip(right, t[8:]) if a == b)
                if m > best_m:
                    best_m = m
                    best_tag = t
            tag = best_tag

        umi_start = end + 7
        raw_umi = seq[umi_start:umi_start + 9]
        if len(raw_umi) < 9:
            return None
        chars = list(raw_umi)
        if chars[7] == 'T':
            chars[7] = 'A'
        if chars[8] == 'T':
            chars[8] = 'A'
        return (tag, ''.join(chars))
