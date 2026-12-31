import sys,time,torch,numpy as np
from phantom import case,metrics
from solver.diffeo import register
from models.lku2d import FeatureBank
torch.set_num_threads(1)
torch.manual_seed(0)
bank=FeatureBank().eval()
start=time.time()
for seed in map(int,sys.argv[2:]):
    logs=[]
    for i in range(12):
        rows=[]
        for j in range(int(sys.argv[1])):
            scan, truth=case(seed,i,j)
            with torch.no_grad(): feats=bank(scan)
            out=register(feats,scan['marks'])
            rows.append(metrics(scan,truth,out.astype(float)))
        logs.extend(rows)
        print(i, np.round(np.mean(rows,0),5),np.round(np.min(rows,0)[5],4),np.round(np.max(rows,0)[:2],3),flush=True)
    print('summary',seed,np.mean(logs,0),np.max(np.array(logs).reshape(12,-1,7).mean(1),0),time.time()-start,flush=True)
