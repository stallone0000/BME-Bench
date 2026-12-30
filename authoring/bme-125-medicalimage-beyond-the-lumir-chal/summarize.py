import json,re,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'evidence/r2/release'
task=root.parents[1]/'tasks'/root.name
names='landmark surface overlap volume cycle bending'.split()
limits=[list(map(float,r)) for r in re.findall(r'^\| [^|]+ \| ([.0-9]+) \| ([.0-9]+) \|$',(task/'environment/CONTRACT.md').read_text(),re.M)]
assert len(limits)==6

def read(run):
    return json.loads((out/run/'results.json').read_text())['cases']

def table(run):
    rows=read(run)
    if len(rows)!=15:
        print(run,len(rows))
        return
    assert all('errors' in r for r in rows[1:14]),rows
    print(f'\n### {run}\n\n| Error | Pool | Limit | Margin | Worst | Pair | Limit | Margin |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,(a,b) in zip(names,limits):
        vals=[r['errors'][name] for r in rows[1:13]]
        x=rows[13]['errors'][name]
        y=max(vals)
        print(f'| {name} | {x:.9g} | {a} | {100*(1-x/a):.3f}% | {y:.9g} | {vals.index(y)} | {b} | {100*(1-y/b):.3f}% |')
    print('\nMinimum determinant',min(r['min_det'] for r in rows[1:13]))

def summary(runs):
    print('| Run | Reward | Passed checks | Failed pairs | Seconds | Peak bytes |')
    print('|---|---:|---:|---:|---:|---:|')
    for run in runs:
        rows=read(run)
        log=(out/(run+'.log')).read_text()
        m,s=re.search(r'real\s+(\d+)m([.\d]+)s',log).groups()
        peak=int(re.search(r'peak_bytes (\d+)',log)[1])
        reward=(out/run/'reward.txt').read_text().strip()
        assert len(rows)==15 and peak<3*2**30
        failed=sum(not r['passed'] for r in rows[1:13])
        print(f'| {run} | {reward} | {sum(r["passed"] for r in rows)}/15 | {failed}/12 | {60*int(m)+float(s):.3f} | {peak} |')
if __name__=='__main__':
    import sys
    for run in sys.argv[1:]:table(run)
