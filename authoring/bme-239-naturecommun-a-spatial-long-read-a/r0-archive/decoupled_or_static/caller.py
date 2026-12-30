from anchors import BarcodeDetector
from Bio.Align import PairwiseAligner
align=PairwiseAligner(mode='global',match_score=1,mismatch_score=-1,gap_score=-1)
class Caller(BarcodeDetector):
    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        obs=seq[max(0,start-8):start]+seq[end+1:end+7]
        choices=[h[0] for h in hits] or self.barcode_indexer.seq_list
        b=max(choices,key=lambda x:align.score(obs,x))
        umi=seq[end+7:end+16]
        return b,umi[:7]+umi[7:].replace('T','A')
