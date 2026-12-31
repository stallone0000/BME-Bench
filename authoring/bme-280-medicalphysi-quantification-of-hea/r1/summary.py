from pathlib import Path
import json, sys
root=Path(__file__).resolve().parent
def read(name):
    p=root/name
    r=json.loads((p/'results.json').read_text())
    r['reward']=float((p/'reward.txt').read_text())
    r['regime']={c['family']:c['details']['means'] for c in r['cases'] if c['id'].startswith('regime_')}
    r['failed']={c['family']:c['details']['failed_axes'] for c in r['cases'] if c['id'].startswith('regime_') and c['status']=='fail'}
    if r['regime']:
        r['cap']=next(c['details']['limits'] for c in r['cases'] if c['id'].startswith('regime_'))
        r['pool']={c['id'][7:]:c['details']['limit'] for c in r['cases'] if c['id'].startswith('pooled_')}
        r['worst']={k:max(row[k] for row in r['regime'].values()) for k in r['cap']}
        r['headroom']={label:{k:100*(1-r[key][k]/v) for k,v in r[limit].items()} for label,key,limit in [('pooled','pooled_summary','pool'),('worst','worst','cap')]}
    return r
if __name__=='__main__':
    for f in sys.argv[1:]:
        if not (root/f/'results.json').exists(): continue
        r=read(f)
        print(f,r['reward'],r['runtime_sec'],r.get('scan_calls'),r.get('slowest_sec'),r.get('surface_sha256','')[:12])
        if r['reward']:
            for label,row in r['headroom'].items(): print(label,{k:round(v,2) for k,v in row.items()})
        else: print(r['failed'])
