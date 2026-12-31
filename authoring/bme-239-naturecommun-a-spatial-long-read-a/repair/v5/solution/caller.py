"""Quality-weighted cassette observations in the proposed strand."""
import ctypes as ct
from math import log
from pathlib import Path

from anchors import BarcodeDetector

lib = ct.CDLL(str(Path(__file__).with_name("infer.so")))
Array = ct.c_double


class Caller(BarcodeDetector):
    def __init__(self, whitelist):
        super().__init__(whitelist)
        self.tags = whitelist
        self.panel = "".join(whitelist).encode()

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        raw = seq.encode(), bytes(q), start
        n = len(self.tags)
        likelihoods = (Array * n)()
        top = lib.scan(*raw, self.panel, n, likelihoods)
        cutoff = likelihoods[top] * 1e-6
        total = sum(likelihoods) or 1
        weights = {
            self.tags[j]: log(max(1.e-40, v / total))
            for j, v in enumerate(likelihoods) if v >= cutoff
        }
        profile = ct.create_string_buffer(lib.size_bytes())
        cuts = lib.evidence(*raw, self.tags[top].encode(), profile)
        left, right = divmod(cuts, 100)
        return weights, raw[0][left:right], raw, raw[1][left:right]
