"""One mapped-read stream per tissue section."""
from collections import defaultdict
from anchors import BarcodeDetector
from families import ReadAssignment, UMIFilter
from caller import Caller
from umi_filtering import Filter


class Stream:
    def __init__(self, whitelist, short_reads, fragment_starts=None):
        self.detector = Caller(whitelist)
        self.reducer = Filter()
        self.catalog = short_reads
        self.starts = fragment_starts or {}
        self.epoch = self.offset = 0

    def push(self, reads):
        genes = defaultdict(list)
        for i, (gene, blocks, seq, q) in enumerate(reads, self.offset):
            span = blocks[-1][1] - blocks[0][0]
            evidence = BarcodeDetector.find_barcode_umi(self.detector, i, seq, q, span)
            genes[gene].append(ReadAssignment(i, span, tuple(map(tuple, blocks)), evidence))
        out = []
        for gene, group in genes.items():
            self.reducer.gene = gene
            self.reducer.epoch = self.epoch
            self.reducer.short_reads = self.catalog.get(gene, ())
            self.reducer.fragment_starts = self.starts.get(gene, {})
            out.extend(UMIFilter._process_duplicates(self.reducer, group))
        self.epoch += 1
        self.offset += len(reads)
        return out


def process(whitelist, reads):
    return Stream(whitelist, {}).push(reads)
