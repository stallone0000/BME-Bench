import json
from pathlib import Path
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
def scores(label):
    data=json.loads((r/(label+'.json')).read_text())
    return [[c['value'] for c in data['cases'] if c['family']==f and 'value' in c] for f in data['families'] if any('value' in c and c['family']==f for c in data['cases'])]
dev=scores('design')
cal=scores('designcal')
control=scores('designmap')
for i,(d,c,w) in enumerate(zip(dev,cal,control)):
    print('row',i)
    for x,y,z in zip(d,c,w):
        l=round((x+y)/2/(.805 if i!=6 else .82),5)
        print('%.5f'%l,*(round(100*(1-v/l),2) for v in (x,y,z)))
