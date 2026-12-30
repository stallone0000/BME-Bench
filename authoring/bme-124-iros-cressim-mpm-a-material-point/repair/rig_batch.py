"""Generate alternate replay rigs for informative calibration records."""
from pathlib import Path
import numpy as np, sys
from variants import assess
data=np.loadtxt('/study/'+sys.argv[1])
cap=np.array([.0256,.00575,.00270,.00378,.00685,.01375])
excluded=set(int(k)%1200 for k in open('/study/pilot-design.log').readlines()[1].split())
for record in data[int(sys.argv[2]):int(sys.argv[3])]:
    i=int(record[0])
    r=record[1:]/cap
    if i in excluded or max(r[:2])>.825 or max(r[2:5])<.27:continue
    for j in range(1,13):
        print(*assess(i,j),flush=True)
