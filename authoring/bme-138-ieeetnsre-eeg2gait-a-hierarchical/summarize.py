import sys,json
for file in sys.argv[1:]:
 print(file)
 a=open(file).readline()
 if a:
    obj=json.loads(a)
    for i,row in enumerate([*obj['regimes'],obj['pooled'],list(map(max,zip(*obj['regimes']))),obj['maxima']]):
        print('%2s'%i, ' '.join('%7.4f'%x for x in row))
