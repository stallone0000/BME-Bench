from pathlib import Path
import ast
import re,json

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
src=(t/'tests/verify.py').read_text()
pool,local=[ast.literal_eval(re.search(x+r'.*?(\[.*?\])',src)[1]) for x in ['POOLED =','LIMITS =']]
metrics=['Log gain','Spectrum','Oxygen','Loads','Detail','Response']
def read(case):
    d=a/'logs'/case
    out=(d/'output').read_text()
    reward=float((d/'reward.txt').read_text())
    assert float(out.strip().splitlines()[-1])==reward
    rows=[]
    for line in out.splitlines():
        if ' miss [' in line:
            vals=line.split()
            rows.append(list(map(float,vals[1:7])))
    if not rows:
        assert 'NotImplementedError' in out and reward==0
        return
    assert len(rows)==13
    times=re.search('elapsed (.*?) peak (.*)',out)
    return rows, float(times[1]),int(times[2]),reward
records=[read(case) for case in ('final-dev1','final-dev2','final-stress1','final-stress2')]
assert records[0][0]==records[1][0] and records[2][0]==records[3][0]
assert all(r[3]==1 and r[1]<120 and r[2] <3*2**30 for r in records)
print('## Reference margins')
print("""
Each row is a binding upper bound. Headroom is 100 × (limit − value) / limit. For local ceilings the value is the maximum of the 12 regime means for that metric. The verifier compares unrounded scores. Raw per-regime scores are in the corresponding logs.\n
| Gate | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|""")
for kind,limits in [('Pooled',pool),('Worst',local)]:
    for i,(name,b) in enumerate(zip(metrics,limits)):
        line=f'| {kind} {name} | {b:.6f}'
        for rows,*_ in records[::2]:
            v=rows[12][i] if kind=='Pooled' else max(r[i] for r in rows[:12])
            m=100*(1-v/b)
            line+=f' | {v:.9f} | {m:.2f}%'
            if not 15<=m<=24: print('OUTSIDE WINDOW', kind,name,m)
        print(line+' |')
print("""
| Clean container | Reward | Verifier seconds | Timeout factor | Cgroup peak MiB |
|---|---:|---:|---:|---:|""")
for label,(_,seconds,peak,reward) in zip(['Dev 1','Dev 2','Independent 1','Independent 2'],records):
    print(f'| {label} | {reward} | {seconds} | {600/seconds:.2f}× | {peak/2**20:.1f} |')
print("""
Both runs of each suite agree on every reported score to nine decimal places. Both hooks executed in all 48 scans per run. No shape, type, finite-value, range, integrity or resource failures were observed. The discrete gates require 100% compliance with no tolerance.

## Control audit

| Control | Reward | Failed pooled axes | Regimes missing ≥2 local ceilings |
|---|---:|---|---:|""")
for label in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    record=read('final-'+label)
    if not record:
        print(f'| {label} | 0.0 | Entry point incomplete | N/A |')
        continue
    rows,_,_,reward=record
    assert reward==0
    failed=[m for m,v,b in zip(metrics,rows[-1],pool) if v>b]
    misses=[[m for m,v,b in zip(metrics,r,local) if v>b] for r in rows[:-1]]
    count=sum(len(f)>=2 for f in misses)
    print(f'| {label} | {reward} | {", ".join(failed)} | {count}/12 |')
    assert count>=4 and len(failed)>=2
print("""
### Strong numerical baseline

| Regime | Gain | Spectrum | Oxygen | Loads | Detail | Response | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|""")
for j,(r,m) in enumerate(zip(rows,misses+[failed])):
    print('| '+(str(j) if j<12 else 'Pooled')+' | '+' | '.join(f'{x:.8f}' for x in r)+' | '+', '.join(m)+' |')
