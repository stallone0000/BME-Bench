from pathlib import Path
import json
for p in sorted(Path('logs/repair').glob('*.json')):
    data=json.loads(p.read_text())
    if not data.get('pooled_summary'):continue
    print(p.name)
    for i in range(12):
        print(i+1,*['%.6f'%c['metrics']['value'] for c in data['cases'] if c['family'].startswith('group_%02d_'%i)])
    for m in ['pooled','max_group']:
        print(m,*['%.7f'%c[m] for c in data['pooled_summary'].values()])
