import sys, pathlib
def scores(path):
    return [[float(x) for x in row.split()[2:]] for row in open(path) if row.startswith("row ")]
a,b = map(scores,['cal3.log','cal4.log'])
assert len(a)==len(b)==11
def ceiling(x,y,ratio):
    return round((.5*x+.5*y)/ratio,2)
limits=[[ceiling(x,y,.805 if i<10 else .825) for x,y in zip(r,t)] for i,(r,t) in enumerate(zip(a,b))]
for sc in a,b:
    for i,row in enumerate(sc):print(i,*[round(100*(1-x/c),1) for x,c in zip(row,limits[i])])
p=pathlib.Path(sys.argv[1])/'tests/verify.py'
q=pathlib.Path(sys.argv[1])/'environment/CONTRACT.md'
table='| Subset | Wave | Slope | Excursion | ST | T | Outage |\n|---|---:|---:|---:|---:|---:|---:|'
for key,row in zip(['I + V2','II + V2','I + II','V2 + V5','Rotation','Motion','Loss','Gradual','Moderate','Brisk','Pooled'],limits):
    table+='\n| '+key+' | '+' | '.join(f'{v:.2f}' for v in row)+' |'
print(table)
if len(sys.argv)>2:
    assert 'LIMIT_TABLE' in q.read_text()
    p.write_text(p.read_text().replace('np.full(6, 15.)','np.array('+repr(limits[-1])+')').replace('np.full((10,6), 20.)','np.array([\n    '+',\n    '.join(map(repr,limits[:-1]))+'\n])'))
    q.write_text(q.read_text().replace('LIMIT_TABLE',table))
