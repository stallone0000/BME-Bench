import ast,json,hashlib,sys
from pathlib import Path
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
g=(t/'tests/hidden_grader.py').read_text()
limits=ast.literal_eval(g.split('LIMITS = ')[1].split('REGIME_BLOCKS =')[0].strip())
groups=ast.literal_eval(g.split('REGIME_BLOCKS = ')[1].split('WALL_LIMIT_SEC =')[0].strip())
assert len(groups)==7
for k in 'ABCDEF':
    for x,y in [('low_slip','high_slip'),('mild_attenuation','strong_attenuation'),('high_precision','low_precision')]:
        assert sorted(groups[x]+groups[y])==[1,2,3,4,5]
        assert limits['pooled'][k]<(3*limits[x][k]+2*limits[y][k])/5
def inspect(name,oracle):
    data=json.loads((here/name/'results.json').read_text())
    assert data['reward']==float(oracle) and data['counts']['total']==113
    cases=data['cases']
    for c in cases:
        if c['family']!='regime_and_pooled_slas':
            assert c['pass'],(name,c)
    rows=[c for c in cases if c['family']=='regime_and_pooled_slas']
    assert len(rows)==42
    margins={}
    failed=set()
    for c in rows:
        k=c['name'][4:]
        scope,metric=k.rsplit('_',1)
        assert c['limit']==limits[scope][metric]
        assert c['pass']==(c['value']<=c['limit'])
        if not c['pass']: failed.add(scope)
        margins[k]=100*(1-c['value']/c['limit'])
    if oracle:
        assert max(margins.values())<28
        assert data['wall_sec']<=120
    else:
        assert 'pooled' in failed and len(failed)>=5
    return data,margins,sorted(failed-{'pooled'})
if __name__=='__main__':
    panels=[]
    for name in sys.argv[1:]:
        data,m,f=inspect(name,name.startswith(('oracle','fresh','repeat')))
        print(name, data['reward'],data['wall_sec'],min(m.values()),max(m.values()),f)
        if name.startswith('oracle'):
            assert min(m.values())>=15 and max(m.values())<=24
        if name.startswith('fresh'):
            panels.append(m)
    if panels:
        from statistics import mean
        pooled=[mean(row[k] for row in panels) for k in panels[0]]
        print('Validation headroom by score across panels',min(pooled),max(pooled))
        assert min(pooled)>=15 and max(pooled)<=24
        print('Individual panels outside the design band',sum(min(row.values())<15 or max(row.values())>24 for row in panels))
