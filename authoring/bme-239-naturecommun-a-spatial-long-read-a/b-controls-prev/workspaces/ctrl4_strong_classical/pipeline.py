from families import UMIFilter
from anchors import BarcodeDetector
from collections import defaultdict
from caller import Caller
from umi_filtering import Filter
from families import ReadAssignment

def process(whitelist, reads):
    detector = Caller(whitelist)
    reducer = Filter()
    genes = defaultdict(list)
    for i,(gene,blocks,s,q) in enumerate(reads):
        span = blocks[-1][1] - blocks[0][0]
        evidence = BarcodeDetector.find_barcode_umi(detector,i,s,q,span)
        genes[gene].append(ReadAssignment(i,span,tuple(map(tuple,blocks)),evidence))
    out = []
    for group in genes.values():
        out.extend(UMIFilter._process_duplicates(reducer,group))
    return out
