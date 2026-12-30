from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
import sys
size=int(sys.argv[1])
root=Path('/study')
excluded=set()
sources=[np.loadtxt(root/f"clean_{i}.log",ndmin=2) for i in range(0,size,24)]
data=np.vstack(sources+[np.loadtxt(root/f'rig{i}.log',ndmin=2) for i in range(0,size,24)])
data=data[[int(r[0])%1200 not in excluded for r in data]]
mean=np.array([.01405,.00205,.000955,.00121,.00271,.0072])
single=np.array([.0256,.00575,.00270,.00378,.00685,.01375])
x=data[:,1:]
for tol in [.0075,.01,.0125,.015,.0175,.02,.0225,.025]:
    ratio=x/single
    ok=ratio.max(1)<=.79+tol
    idx=data[ok,0].astype(int)
    A=np.vstack([np.eye(12)[idx%12].T,(x[ok]/mean).T/12,(ratio[ok]>=.79-tol).T])
    lower=np.r_[np.ones(12),np.full(6,.79-min(tol,.015)),np.ones(6)]
    upper=np.r_[np.ones(12),np.full(6,.79+min(tol,.015)),np.full(6,12)]
    res=milp(np.zeros(len(idx)),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,lower,upper),options={'node_limit':5000})
    if res.x is not None:
        ids=sorted(idx[res.x>.5],key=lambda n:n%12)
        print('tol',tol)
        print(*ids)
        print(x[ok][res.x>.5].mean(0)/mean,x[ok][res.x>.5].max(0)/single)
        break
print('available maxima by axis')
for j in range(6):
    for n in np.argsort(abs(ratio[:,j]-.8)+(ratio.max(1)>.85))[:3]: print(int(data[n,0]),ratio[n].round(3))
