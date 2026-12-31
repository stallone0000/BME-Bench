import json
from pathlib import Path
folder = Path(__file__).resolve().parent
def read(name):
    return json.loads((folder / (name + '.json')).read_text())
def recs(r):
    return [c for c in r['cases'] if c['id'].startswith('rec_')]
def failed(r, k):
    return [c for c in recs(r) if sum(v>r['ceilings']['individual'][m] for m,v in c.get('metrics',{}).items())>=k]
if __name__ == '__main__':
    for path in sorted(folder.glob('*.json')):
        if not path.stat().st_size: continue
        r=read(path.stem)
        print(path.stem,r.get('counts'),r['elapsed_sec'],'mean',*[v['mean_headroom_pct'] for v in r['headroom_pct'].values()],'worst',*[v['indiv_headroom_pct'] for v in r['headroom_pct'].values()],'dual misses',len(failed(r,2)))
