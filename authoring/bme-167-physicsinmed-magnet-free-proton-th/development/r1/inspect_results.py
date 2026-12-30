from pathlib import Path
import json,sys
root=Path(__file__).resolve().parents[2]
def fetch(name):
    return json.loads((root/'results/r1'/f'{name}.json').read_text())
def rows(d):
    return [r for r in d['cases'] if 'plan_sha256' in r]
def safety(d):
    return {a:100*(1-max(r['metrics'][a] for r in rows(d))/v) for a,v in dict(max_target=13.8,max_distal=10.4,max_entrance=12.9).items()}|{a:100*(min(r['metrics'][a] for r in rows(d))/v-1) for a,v in dict(min_d95=7.5,min_v95=65).items()}
def info(d):
    return {'pooled':d['summary']['headroom_pct'], **{f[:2]:v for f,v in d['summary']['regime_worst_headroom_pct'].items()},'safety':safety(d)}
if __name__=='__main__':
    for name in sys.argv[1:]:
        d=fetch(name)
        print(name,d['counts'],d['summary']['elapsed_sec'],d['summary']['max_rss_mib'])
        if not rows(d):continue
        print(d['summary']['means'])
        print('worst time',max(r['elapsed_sec'] for r in rows(d)))
        if d['counts']['fail']:
            print([(r['name'],r['detail'][:160]) for r in d['cases'] if not r['passed']])
            continue
        for k,v in info(d).items():
            print(k,*(round(n,3) for n in v.values()))
        for r in rows(d):
            print(r['name'], {k:round(v,3) for k,v in r["headroom_pct"].items() if v>28 or v<15})
