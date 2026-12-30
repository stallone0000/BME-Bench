import json, sys
from statistics import mean
def read(name):
    rows=[json.loads(l.split(' ',2)[2]) for l in open(name) if l.startswith('case ')][:10]
    return [[v*v if i in [0,2,3] else v for i,v in enumerate(row)] for row in rows]
def pr(row):
    return ' '.join(f'{x:7.4f}' for x in row)
for fn in sys.argv[1:]:
    print(fn)
    rows=read(fn)
    for i,row in enumerate(rows):
        print(i,pr(row))
    print('mean',pr(map(mean,zip(*rows))))
    print('max ',pr(map(max,zip(*rows))))
