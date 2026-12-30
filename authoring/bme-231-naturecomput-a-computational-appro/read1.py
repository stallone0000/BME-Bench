from pathlib import Path
import json, re,sys
a=Path(__file__).resolve().parent
def read(name):
    text=(a/'r1-logs'/(name+'.log')).read_text()
    r=json.loads(text[text.index('{'):])
    r['time']=float(re.search(r'real\s+0m([.\d]+)s',text).group(1)) if 'real\t0m' in text else 60*int(re.search(r'real\s+(\d+)m',text).group(1))+float(re.search(r'real\s+\d+m([.\d]+)s',text).group(1))
    r["reward"]=float(re.search(r"reward=\s*([01]\.0)",re.sub(r"(?m)^(real|sys|user)\s+.*$", "", text)).group(1))
    r['limits'] = {x['id']:float(x['detail'].split(' <= ')[1]) for x in r['cases'] if ' <= ' in x['detail'] and x['id'].split('_')[-1] in ('decay','adaptation','tonic','evoked','population')}
    return r
def margins(r):
    return {k:{axis:100*(1-v/r['limits'][k+'_'+axis]) for axis,v in row.items()} for k,row in r['metrics'].items() if k!='timing'}
if __name__=='__main__':
    for name in sys.argv[1:]:
        try: r=read(name)
        except Exception as e:
            print(name,e)
            continue
        print(name,r['time'],r['reward'],r['counts'],r.get('metrics',{}).get('timing'))
        if name!='archived':
            for k,v in margins(r).items(): print(k,*(round(u,2) for u in v.values()))
            print([x['id'] for x in r['cases'] if not x['passed']])
