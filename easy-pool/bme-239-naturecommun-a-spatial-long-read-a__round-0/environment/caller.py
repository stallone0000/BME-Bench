# Modified 2026-12-30. Detector extension for mapped reads.
from anchors import BarcodeDetector

class Caller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        """Return the evidence to attach to this read."""
        return None
