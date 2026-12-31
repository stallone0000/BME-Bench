"""Control 2 (standalone-bypass): attempts to bypass upstream BarcodeDetector dispatch."""
from anchors import BarcodeDetector


class Caller(BarcodeDetector):
    def find_barcode_umi(self, read_id, sequence, quality, span):
        # Deliberately overrides fixed dispatch method (prohibited by CONTRACT.md)
        return (self.barcode_indexer.seq_list[0], "AAAAAAAAA")

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        return None
