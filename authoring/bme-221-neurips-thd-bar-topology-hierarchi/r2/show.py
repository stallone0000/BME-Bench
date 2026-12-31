from pathlib import Path
import json,sys
def metrics(folder):
 d=json.loads((Path('r2')/folder/'results.json').read_text())
 return d, {k['name'].rsplit('_',1)[0].capitalize():{} for k in d['cases'] if 'value' in k.get('metrics',{})}
def read(folder):
 d,val=metrics(folder)
 for k in d['cases']:
    if 'value' in k.get('metrics',{}):
        n,ax=k['name'].rsplit('_',1)
        val[n.capitalize()][ax]=k['metrics']['value']
 return d,val
if __name__=='__main__':
 for name in sys.argv[1:]:
    d,val=read(name)
    print(name,d['counts'],d['elapsed_sec'])
    for k,v in val.items(): print('%10s'%k,' '.join('%8.5f'%x for x in v.values()))
    print([k['detail'][:200] for k in d['cases'] if not k['passed'] and 'value' not in k.get('metrics',{})][:3])
