from pathlib import Path
import json
for f in sorted(Path(__file__).parent.glob('*-*/results.json')):
    data=json.loads(f.read_text())
    print(f.parent.name,data['reward'],round(data['wall_time_sec'],2),len(data['errors']), data.get('peak_rss_mib'))
    for c in data['cases']+([data['pooled']] if 'pooled' in data else []):
        print(c.get('id','pool'),len(c.get('errors',[])), len(c['failed_axes']),[round(v*1e6,2) for v in c['values'].values()],[round(v,2) for v in c['headroom_pct'].values()])
