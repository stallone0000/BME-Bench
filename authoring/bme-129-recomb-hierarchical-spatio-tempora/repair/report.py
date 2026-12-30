import json,re,ast
from stats import stats
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
d=a/'repair/final'
src=(t/'tests/check.py').read_text()
limits=[ast.literal_eval(re.search('^'+key+' = (.*)$',src,re.M)[1]) for key in ['pool','local']]
axes='Short Archive Change System Missing Motion'.split()
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oriented_map']
runs=['dev1','dev2','unseen1','unseen2']+controls
info={}
for name in runs:
    path=d/(name+'.log')
    s=path.read_text()
    result=json.loads(s[s.index('{'):])
    reward=float(re.search('reward (.*)',s)[1])
    assert reward==float(name not in controls),name
    info[name]=(*stats(path),float(re.search('elapsed_ms (.*)',s)[1])/1000,int(re.search('memory_peak (.*)',s)[1]),reward)
    rows=info[name][0]
    for row,case in zip(rows,[case for case in result['cases'] if 'scores' in case]):
        row[:] = [x*base/cap for x,base,cap in zip(row,limits[1],case['limits'].values())]
    if rows:
        info[name]=(rows,info[name][1],list(map(max,zip(*rows))),*info[name][3:])
    assert info[name][4] <= 3*1024**3
    if reward:
        assert info[name][3]<120 and result['counts']['pass']==20
for name in ['dev','unseen']:
    assert info[name+'1'][0]==info[name+'2'][0]
baseline=(a/'repair/before.md').read_text().split('## Upstream execution')[0]
out=[baseline, (a/'repair/notes.md').read_text(),'''## Measured oracle margins

Each margin is 100 × (1 − error / ceiling). The local figure uses the maximum over all 12 regimes after dividing Short, Change and System by F, as their local ceilings scale by F. The raw pooled scores have no adjustment. Both repetitions returned identical full-precision score vectors within each suite. Physical tests are feasibility conditions.

| Axis | Lock | Ceiling | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for j,key in enumerate(axes):
    for i,lock in enumerate(['pool','maximum']):
        limit=limits[i][j]
        values=[info[x][i+1][j] for x in ['dev1','unseen1']]
        assert all(.15 <= 1-x/limit <= .24 for x in values)
        out.append(f'| {key} | {lock} | {limit} | '+ ' | '.join(f'{x:.8f} | {100*(1-x/limit):.2f}%' for x in values)+' |')
out.append('''
## Docker verification

Each oracle execution passed the source and memory checks, 12/12 regimes including all correlation, rank, power and pooling constraints, and 6/6 pooled ceilings. A failed entry point leaves both quantitative locks unscored. Times cover the verifier including imports. Peak is the container cgroup high-water mark in bytes.

| Run | Reward | Regimes passed | Pooled passed | Seconds | Peak |
|---|---:|---:|---:|---:|---:|''')
def passes(seq,lim):
    return sum(x<=y for x,y in zip(seq,lim))
for key,(rows,pool,worst,seconds,peak,reward) in info.items():
    counts=f'{sum(passes(r,limits[1])==6 for r in rows)}/12 | {passes(pool,limits[0])}/6' if rows else '— | —'
    out.append(f'| {key} | {reward} | {counts} | {seconds:.3f} | {peak} |')
out.append('''
### Pooled error by control and axis

Numbers in parentheses count local failures. Rows with no valid outputs are omitted.

| Control | '''+' | '.join(axes)+' |\n|---|'+'---:|'*6)
for name in controls:
    rows,pool,*_=info[name]
    if not rows:continue
    out.append('| '+name+' | '+' | '.join(f'{v:.7f} ({sum(r[i]>limits[1][i] for r in rows)})' for i,v in enumerate(pool))+' |')
for name in controls[-2:]:
    failures=[sum(x>y for x,y in zip(r,limits[1])) for r in info[name][0]]
    out.append(f'\n{name} failed these counts of local axes in site order ' + ', '.join(map(str,failures))+'.')
    assert sum(x>=2 for x in failures)>=4
slowest=max(info[x][3] for x in runs[:4])
out.append(f'\nThe 600 s verifier timeout is {600/slowest:.2f} times the slowest repeated oracle run. The maximum oracle memory peak is {max(info[x][4] for x in runs[:4])/2**30:.3f} GiB. The CPU-only configuration allocates no GPU memory.')
out.append('\n### Instrument checks\n\n~~~\n'+(d/'operations.log').read_text()+'~~~\n')
(a/'A-REPORT.md').write_text('\n'.join(out))
status=json.loads((a/'repair/before.json').read_text())
status['real_system_mechanisms'].append('Local component polarity recovery across bidirectional encoder states')
status['wrong_controls_failed']=len(controls)
status['strong_baseline_failed_regimes']=sum(passes(r,limits[1])<6 for r in info['strong_competent_baseline'][0])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
