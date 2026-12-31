import json,sys
for path in sys.argv[1:]:
    print(path.split('/')[-1])
    lines=open(path).read().splitlines()
    for line in lines:
        if line.startswith('{"regimes":'):
            data=json.loads(line)
            for j,row in enumerate(data['regimes']+[data['pool'],data['worst']]):
                print(j,*(round(v,5) for v in row))
    print(lines[-3:])
