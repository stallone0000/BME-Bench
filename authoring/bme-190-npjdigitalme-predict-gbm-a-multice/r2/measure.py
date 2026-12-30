from pathlib import Path
import sys,json
r=Path(__file__).resolve().parent
def get(name):
    return json.loads((r/name/'results.json').read_text())
def safeguards(result):
    rows=[x['details']['safeguards'] for x in result['cases'] if x['details'].get('safeguards')]
    assert len(rows) in (160,640,800,960)
    return {k:(min if 'min' in k else max)(c[k] for c in rows) for k in rows[0]}
bounds={'max_mag_mm':19.2, 'j_min':.45, 'j_max':2.2, 'round_trip_mm':.038, 'patient_risk':1.}
def margin(x,k):
    return 100*(1-(bounds[k]/x if k=='j_min' else x/bounds[k]))
def vals(data):
    return {(k,m):x for k,a in data['aggregates'].items() for m,x in a['headroom_pct'].items()}
if __name__=='__main__':
 for name in sys.argv[1:]:
    if not (r/name/'results.json').exists(): continue
    d=get(name)
    print(name,d['summary'],d['counts'])
    print('margins outside target',[(key,round(x,2)) for key,x in vals(d).items() if not 15<=x<=24])
    s=safeguards(d)
    print('safeguards',[(k,round(s[k],5),round(margin(s[k],k),3)) for k in bounds])
    print('gates failed',[x['name'] for x in d['cases'] if (not x['passed'] and 'ceiling_' not in x['name'])][:5])
