from phantom import case
from metric import assess
from networks import INR
import time,numpy as np,sys
for i in range(int(sys.argv[1])):
    start = time.time()
    scan, truth = case(5031,i,0)
    a,t = INR.fit_scan(*scan)
    print(i,assess(scan,truth,(a,t)).round(4), np.mean(abs(t-truth[1])), time.time()-start,flush=True)
