from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
import sys
data=np.vstack([np.loadtxt('/study/'+f,ndmin=2) for f in ('qual.log','frozen-qual2.log','frozen-variants.log') if Path('/study/'+f).exists() and Path('/study/'+f).stat().st_size])
mean=np.array([.01405,.00205,.000955,.00121,.00271,.0072])
single=np.array([.0256,.00575,.00270,.00378,.00685,.01375])
x=data[:,1:]
for tol in [.01,.015,.02,.025,.03,.035,.04,.045,.05,.055,.06,.07,.08,.09,.1,.12,.14,.16,.18,.2]:
    ratio=x/single
    ok=ratio.max(1)<=.8+tol
    idx=data[ok,0].astype(int)
    A=np.vstack([np.eye(12)[idx%12].T,(x[ok]/mean).T/12,(ratio[ok]>=.8-tol).T])
    lower=np.r_[np.ones(12),np.full(6,.8-tol),np.ones(6)]
    upper=np.r_[np.ones(12),np.full(6,.8+tol),np.full(6,12)]
    res=milp(np.zeros(len(idx)),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,lower,upper),options={'time_limit':3})
    if res.x is not None:
        ids=sorted(idx[res.x>.5],key=lambda n:n%12)
        print('tol',tol)
        print(*ids)
        print(x[ok][res.x>.5].mean(0)/mean,x[ok][res.x>.5].max(0)/single)
        break
print('available maxima by axis')
for j in range(6):
    for n in np.argsort(abs(ratio[:,j]-.8)+(ratio.max(1)>.85))[:3]: print(int(data[n,0]),ratio[n].round(3))
