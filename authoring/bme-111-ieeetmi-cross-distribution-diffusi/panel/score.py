import json,sys
from pathlib import Path
from statistics import mean
axes=['attenuation','temporal','section','calibration','projection']
def results(path):
 path=Path(path)/'verifier'
 data=json.loads((path/'results.json').read_text())
 assert float((path/'reward.txt').read_text())==float(all(c['pass'] for c in data['cases']))
 return data
def summary(d):
 for ax in axes:
    items=[c for c in d['cases'] if c['name'].endswith('/'+ax)]
    m=next(c for c in d['cases'] if c['name']==ax)
    high=max(items,key=lambda c:c['value'])
    assert len(items)==12 and abs(m['value']-mean(c['value'] for c in items))<1.e-12
    yield ax,m['value'],m['limit'],high['value'],high['limit'],high['name'].split('/')[0]
def margin(v,l):return (1-v/l)*100
if __name__=='__main__':
 for f in sys.argv[1:]:
    d=results(f)
    print(f,d['counts'],d['seconds'])
    if d['counts']['total']!=355:
        print(d['cases'][-1])
        continue
    for ax,v,l,h,c,i in summary(d):
        print('%12s %7.2f %6.2f%% %7.2f %6.2f%% %s'%(ax,v*1e6,margin(v,l),h*1e6,margin(h,c),i))
    print('exam 5',*[round(c['value']*1e6,2) for c in d['cases'] if c['name'].startswith('5/') and 'value' in c])
