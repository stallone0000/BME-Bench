import json, sys, pathlib,re,ast
a=pathlib.Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
names=('rest','adaptation','inhibitory','fast_excitation','pooled')
keys=('decay','adaptation','tonic','population','evoked')
caps=ast.literal_eval(next(x.value.args[0] for x in ast.parse((d/'tests/verify_blind.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='LIMITS'))
def read(path):
    s=path.read_text()
    data=json.loads(s[s.index('{'):])
    sec=re.search(r'real\s+(\d+)m([.\d]+)s',s)
    data['wall']=int(sec[1])*60+float(sec[2])
    data['reward']=float(re.search(r'^(\d\.0)$',s,re.M)[1])
    return data
def rows(data):
    return [[data['metrics'][name][k] for k in keys] for name in names]
def margins(data):
    return [[100*(1-v/c) for v,c in zip(row,cap)] for row,cap in zip(rows(data),caps)]
if __name__=='__main__':
    for path in sorted((a/'r2-logs').glob('*.log')):
        if not path.read_text().strip().endswith('}'): continue
        data=read(path)
        print(path.stem,data['reward'],data['wall'],data['counts'],data['metrics'].get('timing'))
        if 'pooled' in data['metrics'] and path.stem!='archived':
            for n,r,m in zip(names,rows(data),margins(data)):
                print('%17s'%n,' '.join(f'{v:.4f}' for v in r),' | ',' '.join(f'{v:.2f}' for v in m))
        else:print([x['detail'][:160] for x in data['cases'] if not x['passed']][:1])
