"""Independent diagnostics using an unmodified grader in the dev container."""
import sys
sys.path.insert(0,'/tests')
import grade, physics
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path

original = grade.compare
records = []
def diagnostics(c,m,x,p,target):
    n=c['n']
    for u,load in zip(x,p):
        r,drop=physics.fields(c,m,u,load,False)
        _,flow,phi,_,sr,st=physics.fields(c,m,u,load)
        a,b=u[-3:-1]
        h=(b-a)/n
        radii=a+h*(np.arange(n)[:,None]+.5+.5*np.array([-1,1])/np.sqrt(3))
        mass=h*(radii*(1-phi)).sum()/((c['b0']**2-c['a0']**2)*(1-m[5]))
        records.append([np.max(abs(r)),abs(drop.sum()-load),
               max(abs(u[0]-a+c['a0']),abs(u[n]-b+c['b0'])),
               abs(u[-1]-drop[n//2:].sum()/load),abs(mass-1),
               phi.min(),phi.max(),sr.min(),sr.max(),st.min(),st.max(),flow,
               np.min(np.diff(np.linspace(a,b,n+1)-u[:n+1])),drop.min(),
               m[-1]==target[0][-1]])
    return original(c,m,x,p,target)
grade.compare=diagnostics
with TemporaryDirectory() as path:
    assert grade.grade(Path(path))
for name,col in zip('force pressure endpoint mid area phi_min phi_max sr_min sr_max st_min st_max Q dR drop mode'.split(),np.array(records).T):
    print(name,col.min(),col.max())
