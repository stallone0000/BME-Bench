from check import *
def row(*items):return '| '+' | '.join(map(str,items))+' |\n'
paths=['final-results','fresh-results']
def load(folder,name):
    path=here/folder/name
    d=json.loads(path.with_suffix('.json').read_text())
    log=path.with_suffix('.log').read_text()
    return d,int(re.search('elapsed_ns (\\d+)',log)[1])/1e9,int(re.search('peak_bytes (\\d+)',log)[1]),re.search('reward ([0-9.]+)',log)[1]
runs=row('Panel','Code','Reward','Passed / 91','Failed families','Seconds','Peak bytes')+'|---|---|---:|---:|---:|---:|---:|\n'
slow=0
for folder in paths:
    for name in ['oracle1','oracle2']+(['r0_winner','winner_new_physics','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'] if folder==paths[0] else []):
        d,elapsed,peak,reward=load(folder,name)
        count=sum(d['families'][k]['fail']>0 for k in spec['families'])
        if name.startswith('oracle'):slow=max(slow,elapsed)
        runs+=row('Dev' if folder==paths[0] else 'Fresh','`'+name+'`',reward,d['counts']['pass'],count,'%.3f'%elapsed,peak)
metrics=row('Replay frames','Axis','Bound','Dev','Margin','Fresh','Margin')+'|---|---|---:|---:|---:|---:|---:|\n'
scores=[measures(here/folder/'oracle1.json') for folder in paths]
extremes=[]
for k,group in enumerate(['36','44','53','62','71','80','Mean']):
    for j,key in enumerate(spec['axes']):
        u=limits[k][j]
        result=[]
        for table in scores:
            x=table[k][j]
            extremes.append(100-100*x/u)
            result+=['%.8g'%x,'%.3f%%'%extremes[-1]]
        metrics+=row(group,key,u,*result)
comp=row('Axis','Oracle','Greedy','Old fit on new physics','Static','Pooled limit')+'|---|---:|---:|---:|---:|---:|\n'
for j,key in enumerate(spec['axes']):
    comp+=row(key,*['%.7g'%load(paths[0],name)[0]['cases'][j-6]['value'] for name in ['oracle1','strong_competent_baseline','winner_new_physics','decoupled_or_static']],limits[-1][j])
details=here/'results.md'
details.write_text('# Docker runs\n\n'+runs+'\n## Pooled error by method\n\n'+comp+'\n## Duration maxima and pooled means\n\n'+metrics)
print('Worst wall',slow,'runtime ratios',580/slow,600/slow,'margin range',min(extremes),max(extremes))
