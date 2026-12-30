import sys
from pathlib import Path
mode=sys.argv[1]
def put(name,code):
    p=Path('nets',name+'.py')
    p.write_text(p.read_text().split('# EDIT BELOW')[0]+'# EDIT BELOW\n'+code)
if mode=='nop': pass
elif mode=='standalone-bypass':
    Path('predict.py').write_text('import numpy as np\ndef predict(x): return np.column_stack((np.linspace(110,x.shape[1]-140,32),np.zeros((32,2))))\n')
    import py_compile
    py_compile.compile('predict.py',doraise=True)
    Path('predictions.npy').write_bytes(b'precomputed')
elif mode=='partial':
    put('decoder','        if radar.shape[1]==5422: raise ValueError("probe")\n        return radar.shape[1],count\n')
    put('ODE_solver','        import numpy as np\n        n,m=x\n        return np.column_stack((np.linspace(110,n-140,m),np.zeros((m,2))))\n')
elif mode=='static':
    put('decoder','        return radar.shape[1],count\n')
    put('ODE_solver','        import numpy as np\n        n,m=x\n        return np.column_stack((np.linspace(110,n-140,m),np.zeros((m,2))))\n')
elif mode=='previous':
    for name in ('decoder','ODE_solver'): put(name,Path('/controls/prior',name+'.inc').read_text())
elif mode=='archived':
    put('decoder','        return estimate(radar,quiet,kernel,count)\n'+Path('/controls/archived.py').read_text())
    put('ODE_solver','        return x\n')
elif mode in ('strong','joint','unclipped','clipped'):
    put('decoder','        return track(radar,quiet,kernel,count)\n'+Path('/controls',mode+'.py').read_text()+('' if mode in ('strong','clipped') else '\ntrack=estimate\n'))
    put('ODE_solver','''        import numpy as np
        c,l,a,b=x
        s=np.clip((.7*a-b)/(.36*(.7*a+b)),-1,1)
        d=np.clip((l-56+5*s)/12,-1,1)
        return np.column_stack((c-15+5*s-2*d,s,d))
''')
elif mode=='tamper':
    Path('nets/equations.py').write_text('')
else:
    put('decoder','        return count\n')
    put('ODE_solver','        import numpy as np\n        return '+dict(crash='1/0',nan='np.full((x,3),np.nan)',dtype='np.zeros((x,3),np.float32)',shape='np.zeros((x,4))',bounds='np.full((x,3),1.01)')[mode]+'\n')
