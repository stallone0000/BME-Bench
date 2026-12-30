import sys,time,numpy as np
from fields import field
from score import evaluate
from processing.tile import initial, geometry, apply_shifts_by_image_index, export
from alignment import imagestack_compute_registration
from extract import extract_spot_traces
np.set_printoptions(precision=5,suppress=True)
scores=[]
for i in list(map(int,sys.argv[1:])) or range(12):
    start=time.monotonic()
    (data,fid,codes,n,psf,gains,mix,noise,mask),truth=field(i)
    coarse=initial(fid)
    flow=geometry(fid,coarse,imagestack_compute_registration(fid,coarse))
    stack=apply_shifts_by_image_index(data,flow)
    rows=extract_spot_traces(stack,codes,n,psf,gains,mix,noise,mask)
    from scipy.spatial.distance import cdist
    pos,ids,power,_=export(rows,codes,n,mask)
    _,q,j,amp,_=truth
    d=cdist(pos*[2,1,1],q*[2,1,1]); d[ids[:,None]!=j]=100; k=d.argmin(1); ok=d.min(1)<1.25;
    print("wrong",np.sum(~ok),"close",np.sum(cdist(pos[~ok]*[2,1,1],q*[2,1,1]).min(1)<1.25),"dup",np.sum(ok)-len(set(k[ok])), "ratios",np.percentile(power[ok]/amp[k[ok]],[0,2,10,25,50,75,90,98,100]))
    scores.append(evaluate(flow,export(rows,codes,n,mask),truth))
    print(i, len(rows),scores[-1],round(time.monotonic()-start,3),flush=True)
print("pool",np.mean(scores,0),"worst",np.max(scores,0))
