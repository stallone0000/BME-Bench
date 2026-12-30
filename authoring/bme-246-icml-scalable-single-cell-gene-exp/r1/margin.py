from compare import read
import json,sys
for key in sys.argv[1:]:
    rows=read(key)
    limits=json.load(open('limits.json'))
    print(key)
    for r,cap in zip(rows,limits):
        print(' '.join('%6.2f'%(100*(1-x/y)) for x,y in zip(r,cap)))
