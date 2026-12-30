"""Quality-aware alignment of the split tag, UMI and poly-T tail."""
from ctypes import CDLL, POINTER, create_string_buffer, c_char_p, c_int, c_int16
from dataclasses import dataclass
from pathlib import Path

from anchors import BarcodeDetector


_WIDTH = 120
_SHORTS = POINTER(c_int16)
_native = CDLL(str(Path(__file__).with_name("tag_alignment.so")))
_native.align_tags.argtypes = [
    c_char_p, c_char_p, c_char_p, c_int, _SHORTS, _SHORTS, _SHORTS, c_char_p,
]
_native.score_umis.argtypes = [
    c_char_p, c_char_p, _SHORTS, _SHORTS, c_char_p, c_int, c_int, c_int, _SHORTS,
]
_native.align_tags.restype = _native.score_umis.restype = None


@dataclass
class TagAlignment:
    tag: str
    score: int
    call: bytes
    start: int
    end: int
    profile: object


@dataclass
class Evidence:
    sequence: bytes
    quality: bytes
    tag_extent: int
    tail: object
    tags: list

    def score(self, alignment, umis):
        """Score lexically sorted UMI hypotheses against the original bases."""
        if not umis:
            return ()
        result = (c_int16 * len(umis))()
        low = max(0, alignment.start - 9)
        high = min(_WIDTH - 1, alignment.end + 10)
        _native.score_umis(
            self.sequence, self.quality, alignment.profile, self.tail,
            b"".join(umis), len(umis), low, high, result,
        )
        return result


class Caller(BarcodeDetector):
    def __init__(self, barcode_list):
        super().__init__(barcode_list)
        self._whitelist = tuple(sorted(self.barcode_indexer.seq_list))
        self._templates = "".join(self._whitelist).encode()

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        count = len(self._whitelist)
        profiles = (c_int16 * (_WIDTH * count))()
        tail = (c_int16 * _WIDTH)()
        scores = (c_int16 * count)()
        buffer = create_string_buffer(11 * count)
        sequence, quality = seq.encode(), bytes(q)
        _native.align_tags(sequence, quality, self._templates, count,
                           profiles, tail, scores, buffer)
        calls = buffer.raw
        order = sorted(range(count), key=lambda i: -scores[i])
        alignments = []
        for i in order[:24]:
            offset = 11 * i
            if scores[i] < scores[order[0]] - 156 or not calls[offset]:
                break
            profile = (c_int16 * _WIDTH).from_buffer_copy(profiles, i * _WIDTH * 2)
            alignments.append(TagAlignment(
                self._whitelist[i], scores[i], calls[offset:offset + 9],
                calls[offset + 9], calls[offset + 10], profile,
            ))
        return Evidence(sequence, quality, len(quality.rstrip(b"\x0f")), tail, alignments)
