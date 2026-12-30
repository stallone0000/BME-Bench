import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'a-controls/standalone_bypass'))
from predict import standalone
from workload import generate,propagate
def integrate(p,d):
    return dict(dose=d,**dict(zip(("state","flux","speed"),propagate(p,d,"target"))))
def rm(x):return np.sqrt(np.mean(x**2))
def score(a,y):
    s,t=a['state'],y['state']
    return np.array([rm((a['dose']-y['dose'])/y['dose']),rm(s[:,1]-t[:,1]),rm(s[:,0]-t[:,0]),rm(np.log10(s[:,2]/t[:,2])),rm((a['flux']-y['flux'])/np.maximum(y['flux'].mean(0),.002)),rm(np.arcsinh(a['speed'])-np.arcsinh(y['speed']))])

rows=[]
worst=[]
for i in range(12):
    p,d=generate(i)
    truth=integrate(p,d)
    a=standalone(p)
    z=integrate(p,a["dose"])
    worst.append([abs(z[key]-a[key]).max() for key in ['state','flux']]+[abs(np.arcsinh(z['speed'])-np.arcsinh(a['speed'])).max()])
    rows.append(score(a,truth))
print('Bypass invoked manually outside the verifier')
print('Pooled',np.sqrt(np.mean(np.square(rows),axis=0)))
print('Worst',np.max(rows,axis=0))
print('Replay deviation',np.max(worst,axis=0))
