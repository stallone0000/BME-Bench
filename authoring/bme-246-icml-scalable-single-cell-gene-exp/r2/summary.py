from pathlib import Path
import sys,json
for f in sys.argv[1:]:
    r=json.loads(Path(__file__).with_name(f+'.json').read_text())
    print(f,r['counts'],r['reward'],r.get('elapsed_sec'),r.get('peak_rss_mib'))
    for c in r['cases']:
        if not c['passed'] and 'ceiling' not in c['name']:
            print(c['name'],c['detail'][:200])
    for n,d in r.get('regime_metrics',{}).items():
        print(n,' '.join('%8.5f'%m['value'] for m in d.values()),'  ', ' '.join('%5.1f'%m['headroom_pct'] for m in d.values()))
