"""Recompute all accuracy locks from individual commitments outside Docker."""
from pathlib import Path
import json,re,sys,statistics,ast,math
p=Path(__file__).resolve().parent
task=Path('tasks')/p.parent.name
def const(key):
    for n in ast.parse((task/'tests/views.py').read_text()).body:
        if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)==key:
            return ast.literal_eval(n.value.args[0] if isinstance(n.value,ast.Call) else n.value)
    raise KeyError(key)
metrics=const('metrics')
regimes=const('names')
limits=const('limits')
rows=(task/'environment/CONTRACT.md').read_text().split('Each patient maximum |\n')[1].splitlines()[1:7]
assert limits==[[float(x) for x in row.split('|')[2:5]] for row in rows]
def read(label):
    obj=json.loads((p/(label+'.json')).read_text())
    log=(p/(label+'.log')).read_text()
    obj['time']=int(re.search('elapsed_ms=([0-9]+)',log)[1])/1000
    obj['reward']=float(re.search('reward=([0-9.]+)',log)[1])
    obj['seed']=int(re.search('SEED = ([0-9]+)',log)[1])
    items=obj['cases']
    n=sum(c['pass'] for c in items)
    assert obj['counts']=={'total':278,'pass':n,'fail':278-n}
    assert obj['reward']==float(n==278)
    obj['scores']=[c['scores'] for c in items if 'scores' in c]
    if len(obj['scores'])==126:
        means={}
        groups=[['pooled'],regimes,[g+'/'+str(j) for g in regimes for j in range(3)]]
        maxima=[]
        for col,group in enumerate(groups):
            width=126//len(group)
            for k,name in enumerate(group):
                vals=obj['scores'][k*width:(k+1)*width]
                means[name]=[statistics.fmean(z) for z in zip(*vals)]
                for i,metric in enumerate(metrics):
                    c,=[c for c in items if c['family']==name and c['name']==metric]
                    assert c['limit']==limits[i][col]
                    assert math.isclose(c['value'],means[name][i],abs_tol=1e-12)
                    assert c['pass']==(means[name][i]<=limits[i][col])
            maxima.append([max(z) for z in zip(*(means[key] for key in group))])
        obj['means']=means
        obj['maxima']=maxima
        obj['margins']=[[100*(1-score/limits[i][col]) for i,score in enumerate(mx)] for col,mx in enumerate(maxima)]
        obj['failed']=[g for g in regimes if any(v>limits[i][1] for i,v in enumerate(means[g]))]
    return obj

if __name__=='__main__':
    for label in sys.argv[1:]:
        x=read(label)
        print(label,x['reward'],x['counts'],len(x['scores']),x.get('failed'),x.get('error'),x['time'])
        if 'means' in x:
            for name,scores,margins in zip(('pooled','regime','patient'),x['maxima'],x['margins']):
                print(name,' '.join(f'{v:.7f}' for v in scores),' | ',' '.join(f'{v:.3f}%' for v in margins))
