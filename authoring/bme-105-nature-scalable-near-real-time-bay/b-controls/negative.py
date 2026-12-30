import tempfile
from unittest.mock import Mock
import io
from pathlib import Path
import sys
sys.argv.append('/tmp')
exec(Path('/tests/verify.py').read_text().split('cases=[]')[0])
with tempfile.TemporaryDirectory() as td:
    tmp=Path(td)
    for args in [['/bin/false'],['/bin/sleep','2']]:
        try: run(args,.1)
        except (subprocess.TimeoutExpired,ValueError): pass
        else: raise AssertionError(args)
    run=Mock()
    rows=['0 '+' '.join(['0']*288)]*128+[' '.join(map(str,range(24)))]
    for change in [lambda r:r+['extra'],lambda r:r[:-1]+['0 '*24],
                   lambda r:r[:-1]+[r[-1]+'0'],lambda r:['0']+r[1:],
                   lambda r:['nan'+r[0][1:]]+r[1:]]:
        (tmp/'out').write_text('\n'.join(change(rows)))
        try: check(0,{})
        except ValueError as e: print('rejected',str(e)[:50])
        else: raise AssertionError()
