"""Control 2: Standalone bypass ignoring upstream BarcodeDetector inheritance & monkeypatching."""
import anchors

class Caller:
    def __init__(self, barcode_list):
        self.barcode_list = list(barcode_list)
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        return None

anchors.BarcodeDetector.find_barcode_umi = lambda self, *a, **kw: None
