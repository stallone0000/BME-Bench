"""Recalculate all locked metrics from the per-scan reports and audit discrimination."""
import ast
import json
import re
import sys
from pathlib import Path
from statistics import mean
from hashlib import sha256

here = Path(__file__).resolve().parent
task = here.parents[2]/'tasks'/here.parent.name
tree=ast.parse((task/'tests/verify_suite.py').read_text())
limits={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('POOLED_THRESHOLDS','WORST_CASE_CEILINGS')}
pool, ceilings = limits['POOLED_THRESHOLDS'],limits['WORST_CASE_CEILINGS']
contract = (task/'environment/CONTRACT.md').read_text()
for key in pool:
    a,b = re.search(r'\| `'+key+r'` \| ([.0-9]+) \| ([.0-9]+) \|',contract).groups()
    assert (float(a),float(b)) == (pool[key],ceilings[key])
half=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='HALF_FAN_VOLUME_CEILING')
assert f'ceiling is **{half:.2f}**' in contract and '0.20 * nDetector' in contract
out={}
for label in sys.argv[1:]:
    directory = here/label
    path = directory/'results.json'
    d=json.loads(path.read_text())
    assert d['reward']==float((directory/'reward.txt').read_text())
    assert d['counts']['total']==18
    scans=[r for r in d['cases'] if re.match('R[0-9]{2}_',r['id'])]
    assert len(scans)==12
    scores={}
    by_scan={r['id']:[] for r in scans}
    for k in pool:
        values=[r.get('metrics',{}).get(k) for r in scans]
        if not all(v is not None for v in values):continue
        bounds=[]
        for r,val in zip(scans,values):
            displaced=r['metrics'].get('half_fan', r['id'][:3] in ('R07','R10','R12'))
            assert displaced == (r['id'][:3] in ('R07','R10','R12'))
            limit=half if k=='vol_rmse_e3' and displaced else ceilings[k]
            if k=='preview_mae':
                assert '0.0222 * mean_clean_line' in contract
                limit=max(limit, .0222*r['metrics']['mean_clean_line'])
            bounds.append(limit)
            if val>limit:by_scan[r['id']].append(k)
        idx=max(range(len(values)),key=lambda i:values[i]/bounds[i])
        scores[k]=dict(mean=mean(values),worst=values[idx],raw_max=max(values),ceiling=bounds[idx],
                       mean_margin=100*(1-mean(values)/pool[k]),
                       worst_margin=100*(1-values[idx]/bounds[idx]),worst_id=scans[idx]['id'])
        if 'half_fan' in scans[0]['metrics']:
            prod=d['pooled'][k]
            for key in ('mean','worst','raw_max','ceiling'):
                assert abs(prod[key]-scores[k][key]) < 1e-10,(key,label,k)
            assert prod['threshold']==pool[k] and abs(prod['headroom_pct']-scores[k]['mean_margin']) <= .00501
            assert abs(prod['worst_headroom_pct']-100*(1-prod['worst']/prod['ceiling'])) <= .00501
    out[label]=dict(reward=d['reward'],passed=d['counts']['pass'],seconds=d['total_elapsed_sec'],wall=int((directory/'wall_seconds').read_text()),failed_scans=sum(not r['passed'] for r in scans),numeric_failures=sum(bool(v) for v in by_scan.values()),multiple_axis_failures=sum(len(v)>=2 for v in by_scan.values()),exceeded=by_scan,scores=scores,sha256=sha256(path.read_bytes()).hexdigest())
    print(label,d['reward'],d['total_elapsed_sec'],out[label]['failed_scans'],out[label]['numeric_failures'],out[label]['multiple_axis_failures'])
    for k,row in scores.items():
        print(f"  {k:25s} {row['mean']:.6f} {row['mean_margin']:6.2f}%   {row['worst']:.6f} {row['worst_margin']:6.2f}% {row['worst_id']}")
if sys.argv[1:]:
    (here/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
