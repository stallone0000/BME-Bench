from pathlib import Path
import sys,json,statistics
out=Path('results/r2')
keys=['target','motion','distal','interim','heat']
def read(name):return json.loads((out/(name+'.json')).read_text())
def cases(d):return [r for r in d['cases'] if '_regime_' in r['family']]
def plans(d):return {r['name']:r['details'] for r in cases(d) if 'motion' in r['details']}
def metrics(d):return {r['name'].split('pooled_and_regime_')[1]:r['details'] for r in d['cases'] if 'pooled_and_regime_' in r['name']}
def limits(d):
    rows=plans(d).values()
    cap=metrics(d)
    locked=[cap[k][m+'_headroom_pct'] for k in keys for m in ('pooled','regime')]
    ind=[(1-x[k]/cap[k]['regime_limit'])*100 for x in rows for k in keys]
    perreg=[100*(1-max(x[k] for name,x in plans(d).items() if name.startswith(f'r{i}_'))/cap[k]['regime_limit']) for i in range(1,7) for k in keys]
    safety=[max(x[k] for x in rows) for k in ('max_target','max_entrance','max_distal')]+[min(x[k] for x in rows) for k in ('min_d95','min_v95')]
    margins=[100*(1-x/y)*sgn for x,y,sgn in zip(safety,[13.3,9.2,9.85,7.65,65],[1,1,1,-1,-1])]
    return locked,ind,perreg,safety,margins
def runtime(d):
    return (d['elapsed_sec'],max(x['elapsed_sec'] for x in plans(d).values()),max(x['peak_rss_mib'] for x in plans(d).values()))
def failed(d):
    return set(x['family'] for x in cases(d) if not x['passed'])
if __name__=='__main__':
    for k in sys.argv[1:]:
        try:d=read(k)
        except (FileNotFoundError,ValueError):continue
        print(k, d['reward'],d['counts'],len(failed(d)), 'regimes failed')
        if len(plans(d))==12:
            print('wall/worker/RSS',runtime(d))
            if d['reward']:
                for key,val in zip(('locked','individual','regimes','safety','margins'),limits(d)):print(key, round(min(val),4),round(max(val),4),[round(x,4) for x in val] if len(val)<=10 else '')
