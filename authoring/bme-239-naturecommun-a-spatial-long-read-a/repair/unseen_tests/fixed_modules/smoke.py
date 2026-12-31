from pipeline import process
from anchors import BarcodeDetector as D

b = 'ATCCTAGTGGTACA'
seq = D.PCR_PRIMER + b[:8] + D.LINKER + b[8:] + 'ACATTAGGC' + 'T'*30 + 'AGGC'*75
result = process([b], [(0,[(0,120),(360,540)],seq[:120]+seq[-120:],[18]*240)])
for rep,(spot,u),ids in result:
    assert rep == 0 and ids == [0] and spot == b and len(u) == 9
print('Interface OK',result)
