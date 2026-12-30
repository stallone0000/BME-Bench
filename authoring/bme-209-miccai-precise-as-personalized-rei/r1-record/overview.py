import json
from pathlib import Path
a=Path(__file__).resolve().parent
for file in sorted((a/'results').glob('*/results.json')):
    d=json.loads(file.read_text())
    if 'summary' not in d: continue
    s=d['summary']
    prof=[e['details'] for e in d['cases'] if e['family'].startswith('regime_')]
    print(file.parent.name,d['reward'],d['counts']['pass'],sum(1 for k,v in d['families'].items() if k.startswith('regime_') and v['fail']),sum(1 for e in d['cases'] if e['family'].startswith('regime_') and not e['passed']),s['col_means'],s['total_verify_sec'],s['peak_rss_mib'])
    if file.parent.name in ['fresh1','dev1','r0_winner']:
        print([e['max_col_score'] for e in prof])
        print({key:sum(e['blocked'][key] for e in prof) for key in prof[0]['blocked']})
        print('dispatch', [e['dispatch_error'] for e in prof])
        print('forbidden', [e['reason'] for e in prof])
        print('joint violations',sum(p['violations'] for case in d['cases'] if case['id'].startswith('joint_audit') for p in case['details']['profiles']))
        for e in d['cases'][-4:]:
            print(e['details'])
