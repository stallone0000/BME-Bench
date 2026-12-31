import sys,json
for f in sys.argv[1:]:
    with open('logs/'+f+'.txt') as file:
        d=json.loads(file.readline())
    print(f,d['elapsed'])
    for v in [d['mean'],list(map(max,zip(*d['regimes']))),*d['regimes']]:
        print(*(round(x,6) for x in v))
