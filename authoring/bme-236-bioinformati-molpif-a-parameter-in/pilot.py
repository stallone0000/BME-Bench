from fixtures import suite
from score import score
from core.models.model import ScoreModel
from core.models.exact import posterior
import numpy as np,sys,time
n=int(sys.argv[1])
start=time.perf_counter()
model=ScoreModel()
loss=[]
for c in suite(int(sys.argv[2]),n):
    out=model.reconstruct(c)
    loss.append(score(c,out,(out['mass'],out['bonds'])))
    if len(loss)%n==0:
        print(len(loss),np.mean(loss[-n:],axis=0),flush=True)
np.save("/private/logs/loss"+sys.argv[2]+".npy",loss)
print('avg',np.mean(loss,axis=0),time.perf_counter()-start)
