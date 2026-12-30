import numpy as np
from fields import field
from score import evaluate
from processing.tile import geometry,export
from independent import reconstruct
for i in range(12):
    args,truth = field(i)
    data,fid,codes,n,psf,gains,mixing,read_noise,mask = args
    a,q,j,amp,cells = truth
    assert (np.linalg.norm(codes[:,None]-codes[None,:],axis=2)+np.eye(len(codes))*10).min()>=2
    assert (cells>0).all()
    flow = geometry(fid,np.zeros((7,2)),a)
    perfect = np.c_[q,codes[j]*amp[:,None]]
    score = evaluate(flow,export(perfect,codes,n,mask),truth)
    assert abs(score).max()<1e-12
    if i==0:
        for changed in (np.empty((0,24)),np.full((1,24),np.nan),np.c_[q[:1],codes[n:n+1]],np.c_[q[:1],np.zeros((1,21))],np.zeros((4200,24))):
            try:
                export(changed,codes,n,mask)
            except ValueError:
                continue
            raise AssertionError
        for index,value in [((0,0,0),1),((1,0,0),10),((1,0,1),-6)]:
            coeff = np.zeros_like(a)
            coeff[index]=value
            try:
                geometry(fid,np.zeros((7,2)),coeff)
            except ValueError:
                continue
            raise AssertionError
        transform,rows = reconstruct(*args)
        print('Independent reconstruction rows',len(rows))
        print('Independent scores',evaluate(geometry(fid,np.zeros((7,2)),transform),export(rows,codes,n,mask),truth))
print('Truth, codebooks, geometry and invalid arrays OK')
