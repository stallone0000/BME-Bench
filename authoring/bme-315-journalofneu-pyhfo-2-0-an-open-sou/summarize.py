import json,sys
from pathlib import Path
def load(name):
    lines=Path(name+'.log').read_text().splitlines()
    result=json.loads(next(x for x in lines if x.startswith('{')))
    result.update(peak=int(lines[-1]),reward=lines[-2])
    return result

standard=[0,1,2,5,6,10]
def metrics(d):
    rows=d['local']
    return [d['pool']]+[list(map(max,zip(*[x[:5] for i,x in enumerate(rows) if (i in standard)==is_standard]))) for is_standard in (True,False)]+[[max((x[5]+x[6])/2 for x in rows)]]

if __name__=='__main__':
    for name in sys.argv[1:]:
        print(name)
        for m in metrics(load(name)):
            print(*map(lambda x:round(x,5),m))
