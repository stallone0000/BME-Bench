import json,sys
from pathlib import Path
def read(k):
    return json.loads(Path('repair/'+k+'.log').read_text().split('RESULT\n')[1].split('\n}')[0]+'\n}')['cases']
for k in sys.argv[1:]:
    rows=read(k)
    print(k)
    for c in rows:
        if c['name']=='mean':print('%13s'%c['family'],*(round(v,4) for v in c['values']))
    print('max',*[round(max(c['values'][i] for c in rows if 'errors' in c),4) for i in range(4)])
