import sys, time
from phantom import generate,CASES
from metrics import score
from Dicoms_to_vtk import process
import numpy as np
all_s=[]
for i in range(int(sys.argv[1])):
    s=[]
    for j in range(int(sys.argv[2])):
        start=time.time()
        p,t = generate(i, [int(sys.argv[3]),i,j])
        e=process(**p)
        s.append(score(p,t,e))
    all_s.append(np.mean(s,0))
    print(i, np.round(all_s[-1],5),round(time.time()-start,3),flush=True)
print('ALL',np.mean(all_s,0))
