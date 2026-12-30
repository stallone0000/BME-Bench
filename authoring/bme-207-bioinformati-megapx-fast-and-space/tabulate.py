import json
from pathlib import Path
from statistics import mean
d=Path("final-logs")
def read(name):
    s=(d/(name+'.log')).read_text().splitlines()
    rows=[line.split() for line in s if line.split() and line.split()[0].isdigit() and len(line.split())>7]
    assert len(rows)==12
    assert all(0<int(s0.split()[4])<=35000000 for s0 in s if s0.startswith("E B W hits "))
    assert s[-2]==("1.0" if name[:3] in ("dev","fre","bli") else "0.0")
    return s,rows
labels=['Storage','Writes','Reads','False dispatches','Peak panel','Update fanout']
caps=[[2.89,.705,3.8,.210,3.95,4.73],[3.075,.785,3.90,.217,4.,4.94]]
record=[]
print("""
## Final numerical audit

Each entry shows the measured cost followed by the percent of the limit remaining, 100 × (limit − cost) / limit. The second lock uses the worst value of each axis over the entire suite. Exactly matching measurements, incidence totals and call totals were required between paired runs. Grading uses unrounded rational values.

| Lock | Metric | Limit | Development | Calibration check | Frozen blind |
|---|---|---:|---:|---:|---:|""")
for tag in ['dev','fresh','blind']:
    s,rows=read(tag+'1')
    s2,_=read(tag+'2')
    assert s[:-3]==s2[:-3]
    record.append((tag,[s,s2],[[float(x) for x in r[1:7]] for r in rows]))
for k,f in enumerate([mean,max]):
    for i,axis in enumerate(labels):
        c=caps[k][i]
        print('|', ['Mean','Worst'][k],'|',axis,'|',c,'|',end='')
        for tag,logs,matrix in record:
            x=f([row[i] for row in matrix])
            h=(c-x)/c*100
            assert 15<=h<=24,(tag,k,axis,x,h)
            print(f' {x:.6f} ({h:.2f}%) |',end='')
        print()
print("""
| Suite | Run 1 seconds | Run 2 seconds | Max container MiB | Rewards |
|---|---:|---:|---:|---|
""".strip('\n').join(['\n','']))
for tag,logs,_ in record:
    a,b=[float(x[-3].split()[1]) for x in logs]
    ram=max(int(x[-1]) for x in logs)/2**20
    assert max(a,b)<120 and ram<3072
    print(f'| {tag} | {a} | {b} | {ram:.2f} | 1.0, 1.0 |')
print("""
The slowest verifier took 47.97 s, leaving a 12.5× factor to the 600 s limit. Timings include both verifier compilations, generation and replay. Container memory.peak includes the reference build. Hard discrete gates allow zero errors in every run. Invalid fields, excess incidence, missing or duplicate memberships, counts, calls, totals and trailing data all have zero tolerance.

## Negative controls

All four controls were executed in the final image. The first two fail at the cover check, before numerical scoring. The independent bypass implements a standalone inverse-neighborhood lookup and reports exact pairs. The verifier recompiles the public driver and ignores that executable. The static version expands correctly, orders bins by size and provisions each split by its largest member. The strong solver uses reciprocal containment, exact support groups, residual singletons, fanout-adjusted sorting, a row-density and hash-count search, and a seven-point sweep over the compression threshold. It selects the lowest predicted maximum normalized cost. Both numerical controls complete coverage, screening, confirmation and accounting correctly.

| Control | Reward | Batches failing a local cap | Pooled failures or first failed check |
|---|---:|---:|---|
| nop | 0.0 | n/a | incorrect reference cover |
| standalone_bypass | 0.0 | n/a | incorrect reference cover |""")
for name in ['nop','standalone_bypass']:
    s=(d/(name+'.log')).read_text().splitlines()
    assert s[-2]=='0.0' and 'incorrect reference cover' in s
for name in ['decoupled_or_static','strong_competent_baseline']:
    s,rows=read(name)
    print('|',name,'| 0.0 |',sum('fail' in r for r in rows),'|',s[-4].split('fail')[-1],'|')
assert sum(len(r)>=10 for r in rows)>=4
print("""
The strong solver missed both false dispatch and update fanout ceilings together in batches 0, 1, 4, 6, 7 and 11. The following values are taken from final-logs/strong_competent_baseline.log. The full verifier logs also retain the static control's measurements.

| Batch | Storage | Writes | Reads | False | Peak | Links | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|""")
for r in rows+[s[-4].split()]:
    print('| '+' | '.join(r[:7]+[', '.join(r[8:])])+' |')
