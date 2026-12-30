############################################################################
# Copyright (c) 2023-2026 University of Helsinki
# # All Rights Reserved
# See file LICENSE for details.
############################################################################
# Modified 2026-12-30. Trimmed indexing and anchor detection, portable alignment backend.

import math
from typing import List, Tuple, Iterable, Dict, DefaultDict
from collections import defaultdict


class KmerIndexer:
    """
    Basic k-mer indexer using dictionary-based storage.

    Indexes sequences by their k-mers for fast approximate matching.
    Best for small to medium barcode sets.
    """

    def __init__(self, known_strings: Iterable[str], kmer_size: int = 6):
        """
        Initialize k-mer index.

        Args:
            known_strings: Collection of reference sequences (barcodes/UMIs)
            kmer_size: Length of k-mers to use for indexing
        """
        self.seq_list: List[str] = list(known_strings)
        self.k: int = kmer_size
        self.index: DefaultDict[str, List[int]] = defaultdict(list)
        self._index()

    def _get_kmers(self, seq: str) -> Iterable[str]:
        """Generate all k-mers from a sequence using sliding window."""
        if len(seq) < self.k:
            return
        kmer = seq[:self.k]
        yield kmer
        for i in range(self.k, len(seq)):
            kmer = kmer[1:] + seq[i]
            yield kmer

    def _index(self) -> None:
        """Build k-mer index from all sequences."""
        for i, barcode in enumerate(self.seq_list):
            for kmer in self._get_kmers(barcode):
                self.index[kmer].append(i)

    def append(self, barcode: str) -> None:
        """Add a new barcode to the index."""
        self.seq_list.append(barcode)
        index = len(self.seq_list) - 1
        for kmer in self._get_kmers(barcode):
            self.index[kmer].append(index)

    def empty(self) -> bool:
        """Check if index is empty."""
        return len(self.seq_list) == 0

    def get_occurrences(self, sequence: str, max_hits: int = 0, min_kmers: int = 1,
                        hits_delta: int = 1, ignore_equal: bool = False) -> List[Tuple[str, int, List[int]]]:
        """
        Find indexed sequences with shared k-mers.

        Args:
            sequence: Query sequence to search
            max_hits: Maximum number of results (0 = unlimited)
            min_kmers: Minimum shared k-mers required
            hits_delta: Include results within this many k-mers of top hit
            ignore_equal: Skip exact matches

        Returns:
            List of (sequence, shared_kmer_count, kmer_positions) tuples,
            sorted by shared k-mer count (descending)
        """
        barcode_counts: DefaultDict[int, int] = defaultdict(int)
        barcode_positions: DefaultDict[int, List[int]] = defaultdict(list)

        for pos, kmer in enumerate(self._get_kmers(sequence)):
            for i in self.index[kmer]:
                barcode_counts[i] += 1
                barcode_positions[i].append(pos)

        result = []
        for i in barcode_counts.keys():
            count = barcode_counts[i]
            if count < min_kmers:
                continue
            if ignore_equal and self.seq_list[i] == sequence:
                continue
            result.append((self.seq_list[i], count, barcode_positions[i]))

        if not result:
            return []

        top_hits = max(result, key=lambda x: x[1])[1]
        result = filter(lambda x: x[1] >= top_hits - hits_delta, result)
        result = list(sorted(result, reverse=True, key=lambda x: x[1]))

        if max_hits == 0:
            return result
        return result[:max_hits]

def find_polyt_start(seq, window_size=16, polya_fraction=0.75):
    polyA_count = int(window_size * polya_fraction)

    if len(seq) < window_size:
        return -1
    i = 0
    a_count = seq[0:window_size].count('T')
    while i < len(seq) - window_size:
        if a_count >= polyA_count:
            break
        first_base_a = seq[i] == 'T'
        new_base_a = i + window_size < len(seq) and seq[i + window_size] == 'T'
        if first_base_a and not new_base_a:
            a_count -= 1
        elif not first_base_a and new_base_a:
            a_count += 1
        i += 1

    if i >= len(seq) - window_size:
        return -1

    return i + max(0, seq[i:].find('TTTT'))


base_comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N', " ": " "}


def reverese_complement(my_seq):  # obtain reverse complement of a sequence
    lms = list(map(lambda x: base_comp[x], my_seq))[::-1]
    return ''.join(lms)


from Bio import Align
local = Align.PairwiseAligner(mode='local',match_score=1,mismatch_score=-1,gap_score=-1)

def align_pattern_ssw(sequence, start, end, pattern, min_score=0):
    alignments = local.align(sequence[start:end], pattern)
    if alignments.score < min_score:
        return (None,)*5
    x,y = alignments[0].coordinates
    return int(start+x[0]),int(start+x[-1]-1),int(y[0]),int(y[-1]-1),alignments.score

def detect_exact_positions(sequence, start, end, kmer_size, pattern, pattern_occurrences: list,
                           min_score=0, start_delta=-1, end_delta=-1):
    pattern_index = None
    for i, p in enumerate(pattern_occurrences):
        if p[0] == pattern:
            pattern_index = i
            break
    if pattern_index is None:
        return None, None

    start_pos, end_pos, pattern_start, pattern_end, score = None, None, None, None, 0
    last_potential_pos = -2*len(pattern)
    for match_position in pattern_occurrences[pattern_index][2]:
        if match_position - last_potential_pos < len(pattern):
            continue

        potential_start = start + match_position - len(pattern) + kmer_size
        potential_start = max(start, potential_start)
        potential_end = start + match_position + len(pattern) + 1
        potential_end = min(end, potential_end)
        alignment = \
            align_pattern_ssw(sequence, potential_start, potential_end, pattern, min_score)
        if alignment[4] is not None and alignment[4] > score:
            start_pos, end_pos, pattern_start, pattern_end, score = alignment

    if start_pos is None:
        return None, None

    if start_delta >= 0 and pattern_start > start_delta:
        return None, None
    if end_delta >= 0 and len(pattern) - pattern_end - 1 > end_delta:
        return None, None
    leftover_bases = len(pattern) - pattern_end - 1
    skipped_bases = pattern_start
    return max(0, start_pos - skipped_bases), min(end_pos + leftover_bases, len(sequence) - 1)
class BarcodeDetector:
    """
    Split tag barcode detector.

    Detects barcodes split by a linker sequence, with primer and polyT detection.
    """

    LINKER = "TCTTCAGCGTTCCCGAGA"
    PCR_PRIMER = "TACACGACGCTCTTCCGATCT"
    LEFT_BC_LENGTH = 8
    RIGHT_BC_LENGTH = 6
    BC_LENGTH = LEFT_BC_LENGTH + RIGHT_BC_LENGTH
    UMI_LEN = 9
    NON_T_UMI_BASES = 2
    UMI_LEN_DELTA = 2
    TERMINAL_MATCH_DELTA = 2
    STRICT_TERMINAL_MATCH_DELTA = 1

    def __init__(self, barcode_list):
        self.pcr_primer_indexer = KmerIndexer([self.PCR_PRIMER], kmer_size=6)
        self.linker_indexer = KmerIndexer([self.LINKER], kmer_size=5)
        self.barcode_indexer = KmerIndexer(barcode_list, kmer_size=6)

    def find_barcode_umi(self, read_id, sequence, quality, span):
        # The instrument exports windows from both ends, in sequenced order.
        strands = [(sequence[:120],quality[:120]),
                   (reverese_complement(sequence[-120:]), quality[-120:][::-1])]
        def support(pair):
            hits = self.linker_indexer.get_occurrences(pair[0][:72])
            return hits[0][1] if hits else 0
        seq,q = max(strands,key=support)
        polyt = find_polyt_start(seq)
        linker_occurrences = self.linker_indexer.get_occurrences(seq[:72])
        start,end = detect_exact_positions(seq,0,72,self.linker_indexer.k,
                                           self.LINKER,linker_occurrences,min_score=6)
        if start is None:
            start,end = 29,46
        primer_occurrences = self.pcr_primer_indexer.get_occurrences(seq[:start])
        _,primer = detect_exact_positions(seq,0,start,self.pcr_primer_indexer.k,
                                            self.PCR_PRIMER,primer_occurrences,min_score=5,
                                            end_delta=self.TERMINAL_MATCH_DELTA)
        left = max(0,start-self.LEFT_BC_LENGTH) if primer is None else primer+1
        potential = seq[left:start]+seq[end+1:end+self.RIGHT_BC_LENGTH+2]
        hits = self.barcode_indexer.get_occurrences(potential,hits_delta=20)
        return self._find_barcode_umi_fwd(read_id, seq, q, span, start, end, polyt, hits)
