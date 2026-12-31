from pathlib import Path
import sys,json,re
import numpy as np
code=Path('../../tasks/'+Path.cwd().name+'/tests/verify.py').read_text()
exec(code[code.index('POOLED ='):code.index('def sha')])
def read(name):
    lines = Path('logs/'+name+'.log').read_text().splitlines()
    return json.loads(lines[0])
if __name__=='__main__':
    for name in sys.argv[1:]:
        rec=read(name)
        rows=np.array(rec['regimes'])
        s=np.array(rec['safety'])
        print(name,rec['seconds'])
        for r,c in ((np.array(rec['pooled']),POOLED),(rows.max(0),LIMIT)):
            print(r.round(7), (100-100*r/c).round(2))
        print(s.min(0),s.max(0))
        if not rec['passed']:
            print(rows.round(5))
            print((rows>LIMIT).astype(int), (rows>LIMIT).sum(1))
