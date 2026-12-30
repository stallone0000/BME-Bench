from pathlib import Path
import json,statistics
for run in ['dev1','fresh1','unseen1','dev2','fresh2','unseen2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','tv_feedback']:
    try: r=json.loads(Path(run,'verifier/results.json').read_text())
    except OSError:continue
    print(run, r['counts'],round(r['cases'][-1]['seconds'],3))
    if not (run.startswith('dev') or run.startswith('fresh') or run.startswith('unseen')):continue
    for c in r['cases']:
        if c['family']=='pooled':
            worst=max((x for x in r['cases'] if x['name'].endswith('/'+c['name'])),key=lambda x:x['value'])
            print(c['name'],*(f"{x['value']:.9f} {(1-x['value']/x['limit'])*100:.3f}%" for x in (c,worst)))
