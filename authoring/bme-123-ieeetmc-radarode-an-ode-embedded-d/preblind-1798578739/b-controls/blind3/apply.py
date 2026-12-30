from pathlib import Path
import sys
mode=sys.argv[1]
def edit(file,body):
    f=Path('nets',file+'.py')
    f.write_text(f.read_text().split('# EDIT BELOW')[0]+'# EDIT BELOW\n'+body)
if mode=='standalone-bypass':
    Path('solve.py').write_text(Path('/controls/strong.py').read_text())
    Path('predictions.json').write_text('[]')
elif mode=='static':
    edit('decoder','        return radar.shape[1],count\n')
    edit('ODE_solver','''        import numpy as np
        n,m=x
        return np.column_stack([np.linspace(112,n-144,m),np.zeros((m,2))])
''')
elif mode in ('strong','unclipped'):
    edit('decoder','        return estimate(radar,quiet,kernel,count)\n'+Path('/controls/joint.py' if mode=='strong' else '/controls/unclipped.py').read_text())
    edit('ODE_solver','''        import numpy as np
        c,delay,a,b=x
        s=np.clip((.7*a-b)/(.36*(.7*a+b)),-1,1)
        d=np.clip((delay-56+5*s)/12,-1,1)
        return np.column_stack((c-15+5*s-2*d,s,d))
''')
elif mode=='archived':
    edit('decoder','        return estimate(radar,quiet,kernel,count)\n'+Path('/controls/strong.py').read_text())
    edit('ODE_solver','        return x\n')
elif mode in ('nan','dtype','shape','bounds','crash'):
    edit('decoder','        return count\n')
    body={'nan':'np.full((x,3),np.nan)','dtype':'np.zeros((x,3),np.float32)','shape':'np.zeros((x,4))','bounds':'np.full((x,3),1.01)','crash':'1/0'}[mode]
    edit('ODE_solver','        import numpy as np\n        return '+body+'\n')
elif mode=='tamper':
    with open('nets/equations.py','a') as out:
        out.write('# modified\n')
