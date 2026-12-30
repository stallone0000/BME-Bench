import sys, os, runpy, resource
sys.path.insert(0,os.getcwd())
import numpy as np
import unit_cell, ode_functions_solver, rates
from pathlib import Path

counts = [0]*4
def watch(module, name, idx):
    original = getattr(module,name)
    def call(*args,**kwargs):
        result = original(*args,**kwargs)
        if sys._getframe(1).f_code.co_name=='replay':
            counts[idx]+=1
            if idx in (0,2) and any(np.iscomplexobj(x) for x in ([result] if idx==0 else result)):
                raise ValueError('complex output')
        return result
    setattr(module,name,call)

watch(unit_cell.UnitCell,'reconstruct',0)
watch(unit_cell,'_make_chunks',1)
watch(ode_functions_solver,'advance',2)
watch(rates,'mass_action_rates',3)
with np.load(sys.argv[1]) as r:
    n=len(r['width'])
runpy.run_path('bench.py',run_name='__main__')
if counts != [1,1,2*n,2*n]:
    raise RuntimeError('driver call counts')
Path(sys.argv[3]).write_text(str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
