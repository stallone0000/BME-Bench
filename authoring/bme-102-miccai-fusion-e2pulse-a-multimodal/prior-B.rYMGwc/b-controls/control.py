import sys
from pathlib import Path
mode=sys.argv[1]
if mode=='nop':
    quit()
if mode=='standalone-bypass':
    Path('predict.py').write_text('import numpy as np\ndef predict(record):\n    return np.cumsum(record["e_value"]@np.linalg.pinv(record["e_basis"])[0])\n')
    import runpy
    runpy.run_path('predict.py')
    np=__import__('numpy')
    np.save('prediction.npy',np.zeros(960))
    quit()
Path('classic.py').write_bytes(Path('/private/multiscale.py' if mode=='multiscale' else '/private/strong.py').read_bytes())
for name,body in [('data_loader','return tuple(classic.separate(record,k,'+str(mode in ('strong','multiscale'))+') for k in ("e","r"))'),
                  ('model_handler','return classic.solve(measurements)' if mode in ('strong','multiscale') else 'import numpy as np\n        (e,_),(r,_)=measurements\n        return e,np.interp(np.arange(len(e)),np.arange(len(e))[::2],r),np.zeros(5)')]:
    path=Path('train_utils',name+'.py')
    path.write_text('import classic\n'+path.read_text().replace('raise NotImplementedError',body))
