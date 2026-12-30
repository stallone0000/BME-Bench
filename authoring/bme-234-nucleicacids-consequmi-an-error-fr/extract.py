"""Make aligned, anonymized tiles from whole spanning reads. No names or tags."""
import pysam,numpy as np
b=pysam.AlignmentFile('/reads/test.bam')
out={}
for i,row in enumerate(open('/reads/test.bed')):
 if i not in (0,1,2,3,5,6,7,13,14,15):continue
 c,l,r,n=row.split(); l=int(l)
 # Include flanks for multiple crops.
 left=l-310; right=l+490
 reads=[s for s in b.fetch(c,left,right) if s.reference_start<=left and s.reference_end>=right and not s.is_secondary and not s.is_supplementary and s.mapping_quality>0]
 reads=reads[:48]
 cols={}
 for j,s in enumerate(reads):
  seq=s.query_sequence
  last=None
  for q,p in s.get_aligned_pairs():
   if p is not None:
    last=p; minor=0
    if p>=right:break
   else:minor+=1
   if last is None or last<left:continue
   code=(8 if q is None else 'ACGT'.index(seq[q])) 
   if not s.is_reverse: code+=1 if code==8 else 4
   cols.setdefault((last-left,minor),np.full(len(reads),-1,np.int8))[j]=code
 keys=sorted(cols)
 x=np.stack([cols[k] for k in keys],axis=1)
 pos=np.array(keys,np.int32)
 assert (x[:,pos[:,1]==0]>=0).all()
 out[f'x{i}']=x;out[f'p{i}']=pos
 print(i,x.shape,pos[:,1].max(),sum(s.is_reverse for s in reads))
np.savez('/out/tiles.npz',**out)
