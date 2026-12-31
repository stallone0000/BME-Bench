import sys,json
from pathlib import Path
from statistics import mean
def read(src):
    s=Path(src+'.log').read_text()
    return json.loads(s[s.index('\n{')+1:])
def rows(r):
    return list(r['metrics']['regimes'].values())
def both(r):
    return [list(r['metrics']['pooled'].values()),list(map(max,zip(*(row.values() for row in rows(r)))))]
if __name__=='__main__':
    for src in sys.argv[1:]:
        r=read(src)
        print(src,r['reward'],r['timings'])
        if not rows(r):
            print([x for x in r['cases'] if not x['passed']][:2])
            continue
        print(*rows(r)[0])
        for row in [list(x.values()) for x in rows(r)]+both(r): print(*('%.7f'%x for x in row))
