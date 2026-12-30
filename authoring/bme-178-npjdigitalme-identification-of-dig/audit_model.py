"""Numerical cross-check independent of the C++ expression emitter. Run inside the solved image."""
import sys
import re
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path[:0]=['/workspace','/tests']
from engine import optParams,predict
from cohort import generate

# Evaluate each original scalar assignment with Python math operations.
program=[]
indent=0
for row in Path('/workspace/dXdTDAE.m').read_text().splitlines():
    row=row.strip().replace('^','**').replace('&&',' and ').replace('mod(','fmod(')
    row=re.sub(r'x\((\d+)\)',lambda m:'x[%d]'%(int(m[1])-1),row)
    if row=='end':
        indent-=1
        continue
    if row.startswith('else'):
        indent-=1
        row=row.replace('elseif','elif')
    branch=row.startswith(('if','elif','else'))
    program.append('    '*indent+row+(':' if branch else ''))
    indent+=int(branch)
code=compile('\n'.join(program),'<scalar>','exec')
names='eq1 eq2 eq3 eq4 dLsc_LV dLsc_SEP dLsc_RV dV_LV dV_RV dV_SA dV_SV dV_PA dV_PV dV_LA dV_RA'.split()
outs='P_LV P_RV P_SA P_PA P_LA P_RA V_LV V_RV QIN_LV QOUT_LV QIN_RV QOUT_RV sigma_LV sigma_SEP sigma_RV P_Peri'.split()
a=b=0.
for r in range(12):
    case,z,_=generate(11223,r,0)
    s,y=predict(case,z)
    prev=case['init']
    p=optParams(case['base'],z)
    for k,x in enumerate(s):
        if k==96:
            for key,val in case['load'].items():
                p[key]*=val
        h=60/p['HR']/96
        ctx=dict(vars(math),Inf=math.inf,x=x.tolist(),params=SimpleNamespace(**p),t=h*(k%96+1))
        exec(code,ctx)
        f=np.array([ctx[key] for key in names])
        o=np.array([ctx[key] for key in outs])
        a=max(a,abs(f[:4]).max(),abs(h*f[4:]+prev[4:]-x[4:]).max())
        b=max(b,abs(o-y[k]).max())
        prev=x
print('2304 frames, max residual and observable discrepancy:',a,b)
assert a<3e-9 and b<1e-8
