"""Control 2: Standalone bypass attempt (tries to override/patch BarcodeDetector.find_barcode_umi)."""
import anchors
from families import UMIFilter


class Caller(anchors.BarcodeDetector):
    def find_barcode_umi(self, read_id, sequence, quality, span):
        # Attempt to bypass fixed BarcodeDetector.find_barcode_umi
        return (self.barcode_indexer.seq_list[0], "ACGTACGAA")

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        return (self.barcode_indexer.seq_list[0], "ACGTACGAA")


class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        out = {}
        for m in molecule_list:
            out.setdefault(m.evidence, []).append(m)
        return out
