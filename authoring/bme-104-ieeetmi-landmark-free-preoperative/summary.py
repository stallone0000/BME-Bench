import json,sys
from pathlib import Path

def read(name):
    data=Path(name+'.txt').read_text()
    return json.JSONDecoder().raw_decode(data[data.index('{'):])[0]
def scores(report):
    c=report['cases']
    return [c[-1]['values']]+[list(map(max,zip(*(x['values'] for x in part)))) for part in (c[36:48],c[:36])]
if __name__=='__main__':
    for name in sys.argv[1:]:
        r=read(name)
        print(name,r['counts'])
        print([x for x in r['cases'] if 'error' in x][:2])
        for row in scores(r): print(' '.join('%.5f'%x for x in row))
