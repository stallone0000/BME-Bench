import pysam, numpy as np
b=pysam.AlignmentFile('/reads/test.bam')
for row in open('/reads/test.bed'):
 c,l,r,n=row.split(); l=int(l); r=int(r)
 def stats(l,r):
  reads=[s for s in b.fetch(c,l,r) if s.reference_start<=l and s.reference_end>=r and not s.is_secondary and not s.is_supplementary and s.mapping_quality>0]
  return len(reads),sum(s.is_reverse for s in reads)
 print(l,r,n,stats(l,r),[stats(l+i,l+i+200) for i in (-1500,-700,-100,500,1300)])
