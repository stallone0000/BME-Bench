import json,sys
from pathlib import Path
def read(root):
    data=json.loads((root/'results.json').read_text())
    print(root.name,data['counts'],data['reward'], (root/'wall.txt').read_text().strip())
    for c in data['cases'][:-30]:
        if not c['passed'] or c['name'] in ('total_prepare_budget','combined_peak_rss_budget'):print(c['detail'])
    values = {}
    for c in data['cases'][-30:]:
        m=c['metrics']
        values[c['name']]=m.get('pooled',m.get('worst'))
    for i in range(0,30,6):
        print(list(values)[i].split('_')[0],*[round(v,6) for v in list(values.values())[i:i+6]])
    return values
if __name__=='__main__':
    for name in sys.argv[1:]:read(Path(__file__).resolve().parents[1]/'results/r2'/name)
