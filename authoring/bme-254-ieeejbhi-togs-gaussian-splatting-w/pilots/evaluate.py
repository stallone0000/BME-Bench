from phantom import *
from driver import reconstruct
import time,sys
start=time.time()
allrows=[]
for i in range(int(sys.argv[1])):
    sc,z = make(i,987+i)
    row=scores(sc,z,reconstruct(sc))
    print(i,row,time.time()-start,flush=True)
    allrows.append(row)
print('avg',np.mean(allrows,0))
