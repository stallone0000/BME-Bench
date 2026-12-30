import json,sys
from pathlib import Path
def measures(path):
    d=json.loads(Path(path).read_text())
    assert d['counts']['total']==91
    rows=d['cases']
    return [[max(rows[2+7*k+j]['value'] for k in (i,i+6)) for j in range(6)] for i in range(6)]+[[v['value'] for v in rows[-6:]]]
if __name__=='__main__':
 for path in sys.argv[1:]:
    print(path)
    for i,row in enumerate(measures(path)):
        print(i,' '.join('%.5g'%(v/(.8 if i<6 else .82)) for v in row))
