from pathlib import Path
import json,sys
def read(f):
    text=Path(f).read_text()
    return json.loads(text[text.index('{\n  "counts"'):])
def margins(r):
    return [round(100*(1-v/r[ceiling][k]),4) for key,ceiling in [('pooled_scores','ceilings_pooled'),('worst_regime_scores','ceilings_regime')] for k,v in r[key].items()]
if __name__=='__main__':
 for name in sys.argv[1:]:
    try: r=read(name)
    except ValueError: continue
    print(name, r['reward'],r.get('elapsed_sec'),r['sessions_run'],sum(not x['passed'] for x in r['regimes'].values()))
    for key in ('pooled_scores','worst_regime_scores'):
        print(key,' '.join('%.5f'%v for v in r[key].values()))
    print(margins(r))
