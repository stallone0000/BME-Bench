from phantom import case
from metric import assess
from networks import INR
import numpy as np
from inverse import register, deghost
for j in range(3):
    scan, truth = case(5031,7,j)
    raw,valid,m0,offset,nav,cal,sd = scan
    starts = register(raw, valid, m0, nav)
    corrected = deghost(raw,valid,m0,starts)
    new = register(corrected,valid,m0,starts)
    a,t = INR.fit_scan(*scan)
    print(j,assess(scan,truth,(a,t)).round(4),np.max(abs(t-truth[1])))
    for k in np.where(abs(t-truth[1]).max(1)>.01)[0]:
        print(k,offset[k],nav[k],truth[1][k],starts[k],new[k],t[k])
