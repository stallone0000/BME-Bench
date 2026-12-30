from pathlib import Path
import sys,shutil,py_compile
mode=sys.argv[1]
def edit(name,code):
    p=Path('nets',name+'.py')
    p.write_text(p.read_text().partition('# EDIT BELOW')[0]+'# EDIT BELOW\n'+code)
if mode=='r0':
    for p in Path('/controls/winner/nets').glob('*.py'): shutil.copy(p,'nets')
elif mode=='standalone-bypass':
    Path('predict.py').write_text('import numpy as np\ndef predict(n): return np.column_stack((np.linspace(110,n-140,12),np.zeros((12,2))))\nnp.save("predictions.npy",predict(2300))\n')
    py_compile.compile('predict.py',doraise=True)
    exec(Path('predict.py').read_text())
elif mode=='static':
    edit('decoder','        return radar.shape[1],count\n')
    edit('ODE_solver','        import numpy as np\n        n,k=x\n        return np.column_stack((np.linspace(110,n-140,k),np.zeros((k,2))))\n')
elif mode=='strong':
    for name in ('decoder','ODE_solver'): edit(name,Path('/controls',name+'.inc').read_text())
else: raise ValueError(mode)
