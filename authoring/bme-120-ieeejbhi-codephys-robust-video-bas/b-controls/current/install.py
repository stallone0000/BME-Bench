from pathlib import Path
import sys, shutil
def install(name,code):
    path=Path(name+'.py')
    start='        # BEGIN SUBMISSION\n'
    end='        # END SUBMISSION\n'
    before,body=path.read_text().split(start)
    _,after=body.split(end)
    path.write_text(before+start+'        '+code+'\n'+end+after)

mode=sys.argv[1]
if mode=='standalone':
    Path('pulse.py').write_text('''import numpy as np
def reconstruct(rgb):
    return -np.nan_to_num(rgb[...,1].mean((1,2)))
''')
elif mode in ('winner','robust'):
    shutil.copy('/controls/'+mode+'.py','estimator.py')
    for name,fn,args in [('spatial','measure','rgb,reference,response,lag'),('pulse','estimate','traces,gain,lag')]:
        install(name,f'from estimator import {fn}\n        return {fn}({args})')
elif mode!='nop':
    if mode=='strong':
        shutil.copy('/controls/classical.py','.')
        body='from classical import solve\n        return solve(rgb,reference,response,lag)'
    elif mode=='bad':
        body='return rgb, rgb'
    else:
        body='import numpy as np\n        return -np.nan_to_num(rgb[...,1]), np.zeros((8,8))'
    for name,code in [('spatial',body),('pulse','return traces.mean((1,2))')]:
        install(name,code)
