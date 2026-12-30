import sys
from pathlib import Path
b=Path(__file__).resolve().parent
mode=sys.argv[1]
src=b/mode/'src'
src.mkdir(exist_ok=True)
env=b.parents[2]/'tasks'/b.parent.name/'environment'
for file in ('panel','inheritance','consistency'):
    code=(env/(file+'.py')).read_text()
    if mode=='standalone-bypass' and file=='panel':
        code="""import numpy as np
def run(raw):
    y=np.where(raw.alt<0,.5,raw.alt!=raw.phase[:,None])
    x=np.zeros_like(y)
    x[1:]=abs(np.diff(y,axis=0))
    return y,x,np.eye(13)[np.zeros(raw.valid.shape,int)]
"""
    elif file!='panel' and mode not in ('nop','standalone-bypass'):
        code=code.split('# EDIT BELOW')[0]+'# EDIT BELOW\n'
        ref=(b/'calibrate.py').read_text()
        if mode=='static':
            code+=('def measure(p,m,d,b): return b[:,:,:,:,1,0].min(2).argmin(2)\n' if file=='consistency' else """
def infer(p,e):
    y=np.where(p.marker<0,.5,p.marker)
    x=np.zeros_like(y)
    x[1:]=abs(np.diff(y,axis=0))
    return y,x,np.eye(13)[np.where(p.valid,e,0)]
""")
        elif file=='consistency':
            code+=ref[ref.index('def likelihood'):ref.index('def solve')].replace('likelihood(p)','measure(p,mean,dist,best)').replace('    mean,dist,_=consistency.residuals(p)','')
        elif mode=='strong':
            code+=(b/'strong.py').read_text()
        elif mode=='joint':
            code+=ref[ref.index('def solve'):ref.index('if __name__')].replace('solve(p)','infer(p,evidence)').replace('inheritance.marker_table(p)','(p.bits,p.changes,p.marker)').replace('lik=likelihood(p)','lik=evidence')
        else:
            raise ValueError(mode)
    compile(code,file,'exec')
    (src/(file+'.py')).write_text(code)
