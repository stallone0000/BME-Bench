from summarize import *
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
    runs={k:data(k) for k in ['oracle','nop','standalone-bypass','static','strong-competent-baseline']}
print('''
## Results

| Submission | Pass | Fail | Regimes failed | Pooled axes failed | Reward |
|---|---:|---:|---:|---:|---:|''')
for k,rows in runs.items():
    p=sum(x['pass'] for x in rows)
    n=sum(not x['pass'] for x in rows[-13:-1])
    m=sum(a>b for a,b in zip(rows[-1]['errors'].values(),rows[-1]['ceilings']))
    print(f'| {k} | {p} | {len(rows)-p} | {n} | {m} | {float(p==len(rows))} |')
print('''
Headroom is 100 × (ceiling − oracle) / ceiling. Negative values indicate violations. The five axes are displacement, motor field, angle, angular velocity and excess waveform loss.

| Regime | Axis | Oracle | Strong | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|''')
for x,y in zip(runs['oracle'][-13:],runs['strong-competent-baseline'][-13:]):
    for (axis,a),b,c in zip(x['errors'].items(),y['errors'].values(),x['ceilings']):
        print(f"| {x['name']} | {axis} | {a} | {b} | {c} | {100*(1-a/c):.2f}% |")
