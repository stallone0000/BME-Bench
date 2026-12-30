"""Quality-aware alignment of the tag cassette in the proposed orientation."""

import ctypes
from itertools import product
from pathlib import Path

import numpy as np
from anchors import BarcodeDetector


_WIDTH = 76
_BASES = b"ACGT"
_NON_T = b"ACG"
_FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_INTS = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_ALIGN = ctypes.CDLL(str(Path(__file__).with_name("spatial_align.so")))
_ALIGN.spatial_profile.argtypes = (
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
    _FLOATS, _FLOATS, _FLOATS, _FLOATS,
)
_ALIGN.spatial_profile.restype = None
_ALIGN.spatial_score.argtypes = (
    ctypes.c_char_p, ctypes.c_char_p, _FLOATS, _FLOATS, ctypes.c_char_p,
    _INTS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOATS,
)
_ALIGN.spatial_score.restype = None


def _umi_options(raw, quality):
    """Complete one short observation into original-format candidate strings."""
    length = len(raw)
    if length == 9:
        templates = [(raw, quality)]
    elif length == 10:
        templates = [(raw[:i] + raw[i+1:], quality[:i] + quality[i+1:])
                     for i in range(10)]
    elif length == 8:
        templates = [(raw[:i] + b"N" + raw[i:], quality[:i] + b"\x00" + quality[i:])
                     for i in range(9)]
    else:
        return ()

    options = {}
    for observed, scores in templates:
        choices = []
        for i, (base, score) in enumerate(zip(observed, scores)):
            alphabet = _BASES if i < 7 else _NON_T
            if base == ord("N"):
                choices.append(alphabet)
            elif base not in alphabet or score <= 8:
                choices.append(bytes(letter for letter in alphabet if letter != base))
            else:
                choices.append(bytes((base,)))
        if sum(len(letters) > 1 for letters in choices) <= 3:
            for proposal in product(*choices):
                options[bytes(proposal)] = None
        if observed[-2:].find(b"T") == -1 and b"N" not in observed:
            options[observed] = None
    return options


class Evidence:
    __slots__ = ("seq", "q", "profiles", "tail", "tags", "tag_scores", "best",
                 "low", "high", "anchor", "windows", "proposals")

    def __init__(self, seq, q, tags, profiles, tail, generic, anchor):
        self.seq = seq
        self.q = q
        self.tags = tags
        self.profiles = profiles
        self.tail = tail
        self.anchor = anchor

        joint = profiles + generic
        self.tag_scores = joint.max(axis=1)
        self.best = float(self.tag_scores.max())
        positions = np.flatnonzero(joint.max(axis=0) >= self.best - 15)
        self.low = max(0, int(positions[0]) - 2)
        self.high = min(_WIDTH - 1, int(positions[-1]) + 16)
        self.windows, self.proposals = self._windows_and_proposals(joint)

    def _windows_and_proposals(self, joint):
        # Retain different cassette boundaries when the linker, tag or UMI
        # admits an indel. Use the full alignment again when scoring keys.
        starts = joint.max(axis=0)
        preliminary = []
        for start in np.flatnonzero(starts >= self.best - 10):
            tag_column = self.profiles[:, start]
            tag_score = float(tag_column.max())
            for length in (8, 9, 10, 7, 11):
                end = int(start) + length
                if end > self.high:
                    continue
                raw = self.seq[start:end]
                quality = self.q[start:end]
                adjusted_length = min(length, 9)
                # A terminal T requires an error unless it can be the
                # inserted base in a ten-base observation.
                terminal = raw[-2:].count(b"T")
                penalty = 3.1 * abs(length - 9) + 2.9 * terminal
                penalty += 1.6 * sum(score <= 8 for score in quality)
                score = tag_score + float(self.tail[end]) + 1.29 * adjusted_length - penalty
                preliminary.append((score, int(start), raw, quality))
        preliminary.sort(key=lambda item: (-item[0], item[1], item[2]))
        windows = {}
        proposals = {}
        usable = 0
        best_window = preliminary[0][0] if preliminary else -10000
        boundary_limit = 5 if self.anchor > 13 else 7
        for score, start, raw, quality in preliminary:
            if len(windows) < boundary_limit and score >= best_window - 8.5:
                windows.setdefault(raw, None)
            if len(raw) not in (8, 9, 10) or usable >= 4 or score < best_window - 6.5:
                continue
            options = _umi_options(raw, quality)
            if not options:
                continue
            usable += 1
            column = self.profiles[:, start]
            cutoff = float(column.max()) - 8
            candidates = np.flatnonzero((column >= cutoff) & (self.tag_scores >= self.best - 11))
            if len(candidates) > 24:
                order = np.argsort(-column[candidates], kind="stable")
                candidates = candidates[order[:24]]
            tag_ids = tuple(map(int, candidates))
            for umi in options:
                proposals.setdefault(umi, set()).update(tag_ids)
        return tuple(windows), proposals

    def snapshot(self):
        snapshot = Evidence.__new__(Evidence)
        for name in ("seq", "q", "profiles", "tail", "best", "low", "high"):
            setattr(snapshot, name, getattr(self, name))
        return snapshot

    def score(self, pairs):
        if not pairs:
            return ()
        tags = np.fromiter((tag for tag, _ in pairs), dtype=np.int32, count=len(pairs))
        umis = b"".join(umi for _, umi in pairs)
        scores = np.empty(len(pairs), dtype=np.float32)
        _ALIGN.spatial_score(self.seq, self.q, self.profiles, self.tail, umis, tags,
                             len(pairs), self.low, self.high, scores)
        return scores.tolist()


class Caller(BarcodeDetector):
    def __init__(self, whitelist):
        super().__init__(whitelist)
        self.tags = tuple(self.barcode_indexer.seq_list)
        self.encoded_tags = "".join(self.tags).encode("ascii")

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        seq = seq.encode("ascii")
        q = bytes(q)
        profiles = np.empty((len(self.tags), _WIDTH), dtype=np.float32)
        tail = np.empty(_WIDTH, dtype=np.float32)
        generic = np.empty(_WIDTH, dtype=np.float32)
        anchor = np.empty(1, dtype=np.float32)
        _ALIGN.spatial_profile(seq, q, self.encoded_tags, len(self.tags),
                               profiles, tail, generic, anchor)
        return Evidence(seq, q, self.tags, profiles, tail, generic, float(anchor[0]))
