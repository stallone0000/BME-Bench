import json,sys
from pathlib import Path
def read(file):
    s=Path(file).read_text()
    return json.JSONDecoder().raw_decode(s[s.index('{'):])[0]
if __name__=='__main__':
 for file in sys.argv[1:]:
    print(file)
    if Path(file).stat().st_size==0:continue
    d=read(file)
    print(d['counts'],d['meta'].get('wall_sec'))
    for k,v in d['meta'].get('regime_means',{}).items(): print(k[:2],*[round(m,7) for m in v.values()])
    print('pl',*[round(m,7) for m in d['meta'].get('pooled_metrics',{}).values()])
    for c in d['cases']:
        if not c['passed'] and not 'ceiling' in c['detail']: print(c)
