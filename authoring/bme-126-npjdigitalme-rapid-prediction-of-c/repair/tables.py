import json,sys,re
from pathlib import Path
def read(name):
    p=Path(name)
    return json.loads((p/'results.json').read_text())
def run(name):
    c=read(name)['cases']
    return c[1:-1],c[-1]['metrics']
def timing(name):
    text=Path(name,'run.log').read_text()
    seconds=re.search(r'total_seconds (\S+)',text)[1]
    mem=re.search(r'peak_bytes (\d+)',text)[1]
    counts=read(name)['counts']
    return f"| {name} | {Path(name,'reward.txt').read_text().strip()} | {counts['pass']}/{counts['total']} | {seconds} | {mem} |"
names=sys.argv[1:] or ['dev1','fresh1']
metrics=['material','baseline','paced','peaks','false_accept','miss']
print('| Axis | Scope | Ceiling | '+' | '.join(names)+' |')
print('|---|---|---:|'+'---:|'*len(names))
for k,avg,worst in zip(metrics,[1.007,.222,.235,.26,1.85,1.55],[2.23,.64,.77,1.07,4.35,4.9]):
    for scope,cap in [('mean',avg),('max',worst)]:
        row=f'| {k} | {scope} | {cap} |'
        for name in names:
            c,m=run(name)
            v=m[k] if scope=='mean' else max(x['metrics'][k] for x in c)
            row+=f' {v:.6f} ({100*(1-v/cap):.2f}%) |'
        print(row)
print('| regret | max | 0.41 | '+' | '.join(f"{max(x['regret'] for x in run(n)[0]):.6f}" for n in names)+' |')
print()
print('| Run | Reward | Passed | Seconds | Peak bytes |')
print('|---|---:|---:|---:|---:|')
for n in ['nop','standalone_bypass','decoupled_or_static','soft_assignment','strong_competent_baseline']+(sys.argv[1:] or ['dev1','dev2','fresh1','fresh2']):
    print(timing(n))
