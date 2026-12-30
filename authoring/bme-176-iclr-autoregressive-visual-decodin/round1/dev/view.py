from pathlib import Path
import json,sys
def load(name):
    txt=Path('runs/'+name+'.log').read_text()
    return json.loads(txt[txt.index('{\n'):])
if __name__=='__main__':
    for name in sys.argv[1:]:
        res=load(name)
        print(name,res['counts'],res['runtime_sec'],res['peak_rss_mib'])
        for c in res['cases']:
            if 'metrics' in c:
                print(c['id'][:10].ljust(11),*(f'{v:.4f}' for v in c['metrics'].values()))
            elif not c['passed'] and c['family']!='pooled_sla': print(c['id'],c['detail'][:250])
        print(res.get('pooled_metrics'))
