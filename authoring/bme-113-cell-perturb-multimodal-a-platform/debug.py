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
    scores.append(evaluate(flow,export(rows,codes,n,mask),truth))
    print(i, len(rows),scores[-1],round(time.monotonic()-start,3),flush=True)
print("pool",np.mean(scores,0),"worst",np.max(scores,0))
