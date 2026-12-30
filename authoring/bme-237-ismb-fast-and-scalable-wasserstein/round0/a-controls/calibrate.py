import sys,time
from phantoms import generate
from metrics import evaluate
from panel.ot import Transport
import numpy as np
start=time.monotonic()
rows=[]
for j in range(12):
    p,target,prob,m=generate(int(sys.argv[1]),j)
    step=Transport(p).fit_distance_function(p)
    rows.append(evaluate(p,target,prob,m,step))
    print(j,rows[-1],round(time.monotonic()-start,2),flush=True)
print('pool',np.mean(np.square(rows),0)**.5,'max',np.max(rows,0))
