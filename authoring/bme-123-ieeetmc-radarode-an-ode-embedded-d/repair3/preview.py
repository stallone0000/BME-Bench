import sys
sys.path[:0]=['/workspace','/tests']
from phantom import record,REGIMES
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
from nets.readout import cycles,assemble
import numpy as np, torch
with torch.no_grad():
 for k,name in enumerate(REGIMES):
    pairs=[]
    for j in range(9):
        x,truth=record(k,j)
        y=ECGParameterEstimator().eval()(CNNLSTMDecoder().eval()(*x,32))
        pairs.append((y,truth,x[0].shape[1]))
    z=cycles(np.vstack([v for pair in pairs for v in pair[:2]])).reshape(9,2,32,200)
    for (y,truth,n),(a,b) in zip(pairs,z):
        w,t=assemble(y[:,0],a,n)
        v,h=assemble(truth[:,0],b,n)
        dr=5*(y[:,0]-truth[:,0])
        print(*[abs(dr).mean(),abs(np.diff(dr)).mean(),5*abs(t-h).mean(),np.sqrt(np.mean((w-v)**2)),np.sqrt(np.mean((a-b)**2))],flush=True)
