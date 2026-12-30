import sys, runpy
import numpy as np
sys.path.insert(0,'/workspace')
import unit_cell, ode_functions_solver
calls = [0,0,0]
def observe(func,i):
    def traced(*args,**kw):
        direct = sys._getframe(1).f_code.co_name=='replay'
        if direct:
            calls[i]+=1
            if i==0:
                original = {k:np.copy(x) for k,x in args[1].items()}
        result = func(*args,**kw)
        if direct and i==0:
            if original.keys()!=args[1].keys() or any(not np.array_equal(x,args[1][k],equal_nan=True) for k,x in original.items()):
                raise ValueError('changed record')
            if np.iscomplexobj(result):
                raise ValueError('complex dose')
        if direct and i==2 and any(np.iscomplexobj(x) for x in result):
            raise ValueError('complex chemistry')
        return result
    return traced
unit_cell.UnitCell.reconstruct = observe(unit_cell.UnitCell.reconstruct,0)
unit_cell._make_chunks = observe(unit_cell._make_chunks,1)
ode_functions_solver.advance = observe(ode_functions_solver.advance,2)
runpy.run_path('/workspace/bench.py',run_name='__main__')
if calls != [1,1,int(sys.argv[3])]:
    raise ValueError('missing replay calls')
