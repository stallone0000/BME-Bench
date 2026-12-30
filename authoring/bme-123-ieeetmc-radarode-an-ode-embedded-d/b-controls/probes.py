import sys,tempfile,shutil
sys.path.insert(0,'/tests')
from pathlib import Path
from types import ModuleType
for expr in ['np.full((x,3),np.nan)','np.zeros((x,3),np.float32)','np.zeros((x,4))','np.full((x,3),1.01)','np.zeros((x,3))','1/0']:
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv=['check.py',tmp]
        ns={'__file__':'/tests/check.py'}
        exec(Path('/tests/check.py').read_text().split('start=time.monotonic()')[0],ns)
        ns['prepare']()
        for name,code in [('decoder','return count'),('ODE_solver','import numpy as np\n        return '+expr)]:
            path=Path(tmp,'nets',name+'.py')
            path.write_text(path.read_text().partition('# EDIT BELOW')[0]+'# EDIT BELOW\n        '+code+'\n')
        try: ns['run'](0)
        except Exception as exc: print(expr,type(exc).__name__,str(exc))
        else: raise AssertionError(expr)
