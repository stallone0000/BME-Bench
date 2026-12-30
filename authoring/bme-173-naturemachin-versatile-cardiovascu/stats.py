from pathlib import Path
import json
def result(name):
    s=Path('logs/'+name+'.log').read_text()
    return json.JSONDecoder().raw_decode(s[s.index('{\n  "counts"'):])[0]
def scores(name):
    r=result(name)
    return dict(**r['route_scores'],Pooled=r['pooled_scores'])
if __name__=='__main__':
    x,y=map(scores,['pre','pilot'])
    for k in x:print(k, ['%.2f'%(200*(a-b)/(a+b)) for a,b in zip(x[k].values(),y[k].values())])
