import sys,json
def read(n):
    return json.loads(next(l for l in open('checks/'+n+'.log') if l.startswith('{"counts"')))['cases']
for n in sys.argv[1:]:
    cases=read(n)
    print(n,cases[:4])
    print([max(v['integrity'][i] for v in cases if 'integrity' in v) for i in range(3)])
    vals=[v['value'] for v in cases if 'limit' in v]
    for k in range(0,len(vals),6):print(cases[64+k]['family'],*['%.5f'%v for v in vals[k:k+6]])
