import json,sys
from pathlib import Path
root=Path(__file__).parent
def load(name):
    d=root/name
    return json.loads((d/'results.json').read_text())
def verify(name):
    l,r=map(load,[name+'1',name+'2'])
    def ordered(run):
        return sorted(run['cases'],key=lambda c:c['name'])
    assert ordered(l)==ordered(r)
    for x in l,r:
        assert x['counts']==dict(total=198,**{'pass':198},fail=0)
        assert x['peak_bytes']<3*1024**3 and 4*x['seconds']<900
    return [100*(1-c['value']/c['limit']) for c in l['cases'] if 'value' in c]
if __name__=='__main__':
    for key in ('dev','stress'):
        scores=verify(key)
        print(key,min(scores),max(scores))
        assert all(15<=x<=28 for x in scores)
        assert all(18<=x<=24 for x in scores[:6])
