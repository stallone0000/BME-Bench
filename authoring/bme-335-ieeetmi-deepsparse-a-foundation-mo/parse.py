import sys,json
for filename in sys.argv[1:]:
 for l in open(filename):
    if not l.startswith('{'):continue
    r=json.loads(l)
    print(filename)
    for name,limit in [('pooled',[.132,.210,.340,.078,.066]),('worst',[.154,.237,.369,.096,.0715])]:
        print(name,[round(x,6) for x in r[name]], [round(100*(1-x/y),2) for x,y in zip(r[name],limit)])
