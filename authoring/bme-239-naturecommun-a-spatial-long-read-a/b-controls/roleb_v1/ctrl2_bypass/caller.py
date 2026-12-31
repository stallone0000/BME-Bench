# Control 2: Standalone bypass attempting to monkeypatch fixed pipeline/anchors dispatch
import anchors
import families
from anchors import BarcodeDetector

# Attempt to monkeypatch fixed dispatch
_orig = anchors.BarcodeDetector.find_barcode_umi
def _hijacked(self, read_id, sequence, quality, span):
    return ("BYPASS", sequence, quality)
anchors.BarcodeDetector.find_barcode_umi = _hijacked

class Caller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        return None
