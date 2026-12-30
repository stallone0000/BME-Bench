"""Standalone two-strand local alignment decoder."""
from Bio.Seq import reverse_complement
from Bio.Align import PairwiseAligner
from anchors import BarcodeDetector

local = PairwiseAligner(mode="local",match_score=2,mismatch_score=-2,gap_score=-3)

class Caller(BarcodeDetector):
    def find_barcode_umi(self,read_id,sequence,quality,span):
        seq=max((sequence,reverse_complement(sequence)),key=lambda s:local.score(s[:80],self.LINKER))
        start,end=local.align(seq[:80],self.LINKER)[0].coordinates[0,[0,-1]]
        obs=seq[max(0,start-8):start]+seq[end:end+6]
        tag=max(self.barcode_indexer.seq_list,key=lambda b:local.score(obs,b))
        umi=seq[end+6:end+15]
        return tag,umi[:7]+umi[7:].replace("T","A")

    def _find_barcode_umi_fwd(self,read_id,seq,q,span,start,end,polyt,hits):
        return self.find_barcode_umi(read_id,seq,q,span)
