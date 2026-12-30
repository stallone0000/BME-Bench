from pathlib import Path
import json
b=Path(__file__).resolve().parent
jobs=b.parents[2]/'synth/b-verify-jobs'
def read(name):
    if name in ['oracle','nop']:
        path=next((jobs/(b.parent.name+'-'+name)).glob('*/verifier/results.json'))
    else:
        path=b/name/'logs/verifier/results.json'
    data=json.loads(path.read_text())
    assert data['counts']['total']==13
    return data['cases']
def table():
    print('| Run | Pass | Fail | Failed record indices | Pool | Reward |')
    print('|---|---:|---:|---|---|---:|')
    for name in ['oracle','nop','standalone-bypass','static','malformed','strong','archived']:
        z=read(name)
        p=sum(c['pass'] for c in z)
        failed=', '.join(str(i) for i,c in enumerate(z[:-1]) if not c['pass']) or 'none'
        print(f'| {name} | {p} | {13-p} | {failed} | {"pass" if z[-1]["pass"] else "fail"} | {float(p==13)} |')
    print('\n## Quantitative comparisons\n')
    print('| Metric | Oracle | Strong | Archived | Ceiling | Oracle headroom |')
    print('|---|---:|---:|---:|---:|---:|')
    runs=[read(x) for x in ('oracle','strong','archived')]
    def row(label,values,limit):
        print(f'| {label} | '+ ' | '.join(f'{v:.13g}' for v in values)+f' | {limit} | {100*(1-values[0]/limit):.3f}% |')
    for axis,p,w in zip(runs[0][-1]['scores'],[.0061,.00034,.00022,.00029,.007,.0038],[.0081,.0006,.00039,.00068,.0106,.006]):
        row(axis+' pooled',[r[-1]['scores'][axis] for r in runs],p)
        row(axis+' worst',[max(c['scores'][axis] for c in r[:-1]) for r in runs],w)
    for i,(key,lim) in enumerate(zip(['State','Increment','Transformed speed'],[2e-6,2e-6,.0002])):
        row(key,[max(c['consistency'][i] for c in r[:-1]) for r in runs],lim)
    for key,lim in [('total_error',1e-6),('peak_kib',3145728)]:
        row(key,[max(c[key] for c in r[:-1]) for r in runs],lim)
    print('\n### Reproduction on alkaline record 4, seed 813211\n')
    print('| Metric | Oracle | Strong | Archived | Ceiling | Oracle headroom |')
    print('|---|---:|---:|---:|---:|---:|')
    for axis,w in zip(runs[0][-1]['scores'],[.0081,.0006,.00039,.00068,.0106,.006]):
        row(axis,[r[4]['scores'][axis] for r in runs],w)
table()
