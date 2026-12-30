import json,datetime,ast
from pathlib import Path
base=Path(__file__).resolve().parent
task=base.parent.parent.name
def read(name):
    return json.loads((base/(name+'.json')).read_bytes())
def trains(name):
    return [r for r in read(name)['cases'] if 'protocol' in r]
limits=ast.literal_eval(Path('tasks',task,'tests/scans.py').read_text().split('limits = np.array(')[1].split(')')[0])
print('## Native Harbor 0.28.0\n')
print('| Agent | Trial | Reward | Verification seconds | Exceptions | Peak worker MiB | Peak working set MiB |')
print('|---|---|---:|---:|---:|---:|---:|')
for mode in ('oracle','nop'):
    job=Path('synth/b-verify-jobs')/(task+'-'+mode)
    path,=job.glob('*/result.json')
    trial=json.loads(path.read_bytes())
    v=trial['verifier']
    sec=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    reward=(path.parent/'verifier/reward.txt').read_text().strip()
    peak=[max(c.get(k,0) for c in read(mode)['cases'])/2**20 for k in ['rss','working_set']]
    print(f"| {mode} | {path.parent.name.split('__')[-1]} | {reward} | {sec:.6f} | {int(trial['exception_info'] is not None)} | {peak[0]:.2f} | {peak[1]:.2f} |")
    if mode=='oracle': duration=sec
print(f'\nThe 600 s timeout gives {600/duration:.3f}× the measured oracle time. The required minimum is {duration*4:.6f} s.\n')
print('## Discrimination and fault probes\n')
print('| Implementation | Passed | Failed or blocked | Reward | Failed trains by protocol in contract order |')
print('|---|---:|---:|---:|---|')
for mode in ['oracle','nop','standalone','naive','strong','archived','malformed','nan','crash']:
    data=read(mode)
    n=data['counts']['pass']
    fails=', '.join(str(data['families'][k]['fail']) for k in ['staggered','periodic','late','bursts']) if trains(mode) else 'blocked'
    print(f'| {mode} | {n} | {27-n} | {float(n==27)} | {fails} |')
print('\n## Error measurements\n')
print('Each maximum is taken separately across six trains. Parentheses give the zero-based worst train. Margin is 100 × (ceiling − oracle) / ceiling. The JSON records retain full precision.\n')
print('| Scope | Metric | Oracle | Strong | Round 0 | Ceiling | Margin |')
print('|---|---|---:|---:|---:|---:|---:|')
for i,group in enumerate(['mean','staggered','periodic','late','bursts']):
    for axis,limit in zip(['detail','unseen','decay','calibration','inlier'],limits[i]):
        values=[]
        for mode in ('oracle','strong','archived'):
            rows=trains(mode)
            assert len(rows)==24
            if i:
                val,name=max((r['metrics'][axis],r['name']) for r in rows if r['protocol']==group)
                values.append(f'{val:.10f} ({name[-2:]})')
            else:
                val=read(mode)['cases'][-1]['metrics'][axis]
                values.append(f'{val:.10f}')
            if mode=='oracle': margin=100*(1-val/limit)
        print('|',group,'|',axis,'|',' | '.join(values),f'| {limit:.5f} | {margin:.3f}% |')
