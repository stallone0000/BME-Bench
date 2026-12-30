import json,pathlib,sys
a=pathlib.Path(__file__).resolve().parent
v=a/'r1-evidence'
def read(name):
    return json.loads((v/(name+'.json')).read_text())
def margins(d):
    return [100*(1-c['value']/c['limit']) for c in d['cases'][-12:]]
def failed(d):
    return [i for i in d.get('summary',{}).get('regimes',[]) if not any(v['pass'] for k,v in d['families'].items() if k.endswith('_'+i['regime']))]
if __name__=='__main__':
    for name in sys.argv[1:]:
        try: d=read(name)
        except (ValueError,FileNotFoundError): continue
        print(name, d['counts']['fail'],d['reward'],d['summary']['elapsed_sec'],len(failed(d)))
        if 'pooled' in d['summary']:
            print(' '.join('%.2f'%m for m in margins(d)))
