import json,sys
from pathlib import Path
base=Path(__file__).parent
sys.path.insert(0,'tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/tests')
def rows(key):
    f=base/'results'/key/'results.json'
    data=json.loads(f.read_text())
    print(key,data['counts'],data.get('seconds'),data.get('working_bytes'),data.get('rss_bytes'))
    runs=[c['values'] for c in data['cases'] if 'values' in c]
    if len(runs)!=24: print(data['cases'][-1]);return
    for q in range(5):
        group=runs[6*(q-1):6*q] if q else runs
        print(*[round(max(v[k] for v in group) if q else sum(v[k] for v in group)/24,7) for k in runs[0]])
for key in sys.argv[1:]: rows(key)
