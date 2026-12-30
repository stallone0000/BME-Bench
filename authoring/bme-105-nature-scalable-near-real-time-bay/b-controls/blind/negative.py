import tempfile
from unittest.mock import Mock
from pathlib import Path
import sys
sys.argv.append('/tmp')
exec(Path('/tests/verify.py').read_text().split('cases=[]')[0])
with tempfile.TemporaryDirectory() as td:
    tmp=Path(td)
    tmp.chmod(0o755)
    for args in [['/bin/false'],['/bin/sleep','2']]:
        try: execute(args,.1,'/dev/null',tmp/'out')
        except (subprocess.TimeoutExpired,ValueError) as e: print('caught',e)
        else: raise AssertionError(args)
    execute=Mock()
    generate=Mock(return_value=(np.zeros(128),np.zeros((128,12,24)),6))
    rows=['0 '+' '.join(['0']*288)]*128+[' '.join(map(str,range(24))),
          ' '.join(str(1/k) for k in [6,12,24] for j in range(k))]
    for change in [lambda r:r+['extra'],lambda r:r[:-1]+['0 '*42],
                   lambda r:r[:-2]+['0 '*24,r[-1]],lambda r:['0']+r[1:],
                   lambda r:['nan'+r[0][1:]]+r[1:]]:
        (tmp/'out').write_text('\n'.join(change(rows)))
        try: evaluate(0,{})
        except ValueError as e:
            assert str(e)!='biology'
            print('rejected',str(e)[:50])
        else: raise AssertionError()
