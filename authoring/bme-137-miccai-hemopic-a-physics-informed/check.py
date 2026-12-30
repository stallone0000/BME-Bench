from pathlib import Path
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
limits=[list(map(float,line.split())) for line in (t/'tests/limits').read_text().splitlines()]
cfg={'POOL':limits[0],'CAPS':limits[1:]}
def result(key):
    return json.loads((a/'motion'/key/'results.json').read_text())
def rows(key):
    errors=[c['value'] for c in result(key)['cases'] if 'value' in c]
    assert len(errors)==78
    return [errors[i:i+6] for i in range(0,78,6)]
def margins(key):
    return [[(1-x/y)*100 for x,y in zip(v,w)] for v,w in zip(rows(key),limits)]
if __name__=='__main__':
    import sys
    for key in sys.argv[1:]:
        print(key)
        for i,row in enumerate(margins(key)):
            print(i or "Pool",*['%.2f'%s for s in row])
