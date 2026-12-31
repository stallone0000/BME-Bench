import sys,time
sys.path[:0]=[sys.argv[1],'/tests','/workspace']
from phantom import *
from metrics import score
import optics,temporal,stem,predictor
begin=time.monotonic()
scores=[]
for k in range(12):
    group=[]
    for i in range(int(sys.argv[2])):
        x,y,z=sample(k,952071,i)
        a=stem.calibrate(optics.encode(x))
        c=temporal.process(*optics.pool(a))
        out=predictor.predict(c)
        group.append(score(out,y,z))
    print(k,np.round(np.mean(group,0),5),flush=True)
    scores.append(group)
print('mean',np.mean(scores,(0,1)), 'time',time.monotonic()-begin)
