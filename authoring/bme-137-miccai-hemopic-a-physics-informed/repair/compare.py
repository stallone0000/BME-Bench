import json,sys
from pathlib import Path
def values(key):
    d=json.loads((Path(__file__).parent/key/'results.json').read_text())
    print(key,d['counts'],d.get('seconds'))
    return [c['value'] for c in d['cases'] if 'value' in c]
if __name__=='__main__':
    v,w=map(values,sys.argv[1:])
    for i in range(13):
        print(i,*['%5.1f'%(100*(b/a-1)) for a,b in zip(v[i*6:i*6+6],w[i*6:i*6+6])])
