from phantom import *
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
import time
start=time.time()
for name in REGIMES:
 for j in range(3):
    inputs,truth=trial(name,j)
    features=CNNLSTMDecoder()(*inputs)
    out=ECGParameterEstimator()(features)
    err=abs(out-truth)
    print(name,j, np.round(err.mean(0),3), np.round(err.max(0),3),np.where(err[:,0]>3)[0],flush=True)
print(time.time()-start)
