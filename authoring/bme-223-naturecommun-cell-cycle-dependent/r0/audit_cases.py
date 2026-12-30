import subprocess
from phantom import case,REF
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parent
for base in [8364910,41350961,73165039]:
    totals=np.zeros(3,dtype=int)
    for panel in range(12):
        samples=[case(base+panel*100000+j,panel) for j in range(0,480,16)]
        for data,(g,sz,t,m,z) in samples:
            assert np.all(abs(z)<=1+1e-12)
            rows=data.splitlines()
            c,n,j,k,w=map(int,rows[0].split())
            assert n<=200 and w<=200 and k<=80
            segments=defaultdict(list)
            for row in rows[1+c:1+c+n]:
                chrom,h,l,r=map(int,row.split())
                segments[chrom,h].append((l,r))
            for (chrom,h),pieces in segments.items():
                _,length,_,cs,ce,a,b=REF[chrom-1]
                last=0
                for l,r in sorted(pieces):
                    assert l==last+1 and r>=l
                    if last: assert a<last<b and not cs<=last<=ce
                    last=r
                assert last==length
            for row in rows[-w:]:
                _,_,_,_,_,s,d=map(float,row.split())
                assert .05<=s<=10 and .05<=d<=10
        query=str(len(samples))+'\n'+''.join(d for d,_ in samples)
        out=subprocess.check_output([root/'audit'],input=query.encode()).splitlines()
        for (_,meta),line in zip(samples,out,strict=True):
            counts=list(map(int,line.split()))
            assert counts==[(meta[0]==j).sum() for j in (2,1,0)]
            totals+=counts
    print('base',base,'360 cases, circles, linear acentrics, bridges',totals)
