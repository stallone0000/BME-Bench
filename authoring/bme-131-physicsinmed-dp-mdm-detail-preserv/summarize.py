import json,sys
from pathlib import Path
def load(name):
    rows=json.loads((Path(__file__).parent/'repair'/name/'results.json').read_text())['cases']
    data=[r['metrics'] for r in rows if 'metrics' in r]
    return rows,data
if __name__=='__main__':
    for name in sys.argv[1:]:
        rows,data=load(name)
        print(name)
        if not data:
            print(rows[-1])
            continue
        for i,r in enumerate(data):
            print(i,*('%6.3f'%(x*1000) for x in r.values()))
        print('mean',*[round(sum(r[k] for r in data)*1000/len(data),4) for k in data[0]])
        print('max',*[round(max(r[k] for r in data)*1000,4) for k in data[0]])
