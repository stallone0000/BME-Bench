from pathlib import Path
import json,re
def read(name,suite='dev',rep=1):
    return Path(f'{name}-{suite}-{rep}.log').read_text()
def vec(log, key):
    return [float(x) for x in re.search(r'^'+key+r' +\[([^\]]+)\]',log,re.M)[1].split()]
def digest(log):
    return re.search('run digest (.*)',log)[1]
def timing(log):
    return float(re.search('elapsed ([.0-9]+)',log)[1])
def memory(log):
    return int(log.splitlines()[-1])/2**20
def reward(log):
    return log.splitlines()[-2]
labs=['Private miss','Shared miss','False discovery','Altered-bin error','Breakpoint error']
limits={'pooled':[.278,.103,.136,.135,.265],'worst':[.335,.145,.181,.169,.304]}
notes=[]
out=notes.append
out('## Reproducibility and headroom\n')
out('| Suite | Repeat | Reward | Seconds | MiB peak | SHA-256 of segment stream |')
out('|---|---|---|---|---|---|')
logs=[]
for s in ('dev','fresh'):
    for rep in (1,2):
        log=read('oracle',s,rep)
        assert reward(log)=='1.0' and digest(log)==digest(read('oracle',s))
        assert timing(log)<120 and memory(log)<3072
        logs.append(log)
        out(f'| {s} | {rep} | 1.0 | {timing(log):.2f} | {memory(log):.1f} | `{digest(log)}` |')
out(f'\nThe 600 s window is {600/max(map(timing,logs)):.1f}× the longest measured verification. The smoke passed separately. The integrity, dtype, geometry and partition gates passed in both suites. Structural constraints have zero permitted violations. All 65 numerical checks passed each time. Headroom is 100 × (limit − error) / limit.\n')
out('| Lock | Metric | Cap | Dev | Margin | Fresh | Margin |')
out('|---|---|---|---|---|---|---|')
for key,caps in limits.items():
    for lab,cap,x,y in zip(labs,caps,vec(logs[0],key),vec(logs[2],key)):
        for z in (x,y):
            assert .15<=1-z/cap<=.24
        out(f'| {key} | {lab} | {cap:.3f} | {x:.8f} | {1-x/cap:.2%} | {y:.8f} | {1-y/cap:.2%} |')
out('''
## Mechanical controls

The static control uses the same calibrated likelihood as the oracle, marginalizes suppression with a fixed prior and projects independent calls to legal run geometry. The strong control also uses the complete, correctly calibrated front end. It adds log odds with bounded outlier influence, state-dependent penalties, exact constrained Viterbi decoding, smoothed leave-one-out lineage support and a second pass with state and edge bonuses. The initial model and four penalty variants were measured on development panels. The selected setting (0.8 deletion penalty, 0.1 extra entry cost, 1.35 peer bonus) balances shared misses and false discoveries. The main difference is its treatment of dropout as a per-bin mixture and event survival via a constant cost beyond minimum duration. It has no access to hidden truth at execution.

| Control | Suite | Reward | Private | Shared | False discovery | Altered bins | Breakpoints | Pooled failures | Regimes with ≥2 breaches |
|---|---|---|---|---|---|---|---|---|---|''')
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    for s in (['dev','fresh'] if name.startswith('strong') else ['dev']):
        log=read(name,s)
        assert reward(log)=='0.0'
        if 'NotImplementedError' in log:
            out(f'| {name} | {s} | 0.0 | — | — | — | — | — | Missing integration | — |')
            continue
        failures=sum(a>b for a,b in zip(vec(log,'pooled'),limits['pooled']))
        breaches=int(re.search(r'panels with >=2 breaches (\d+)',log)[1])
        assert failures>=2 and breaches>=4
        out(f'| {name} | {s} | 0.0 | ' + ' | '.join(f'{v:.8f}' for v in vec(log,'pooled'))+f' | {failures} | {breaches} |')
out('''
All controls failed. The strong control cleared private sensitivity on both suites. It breached false discovery and breakpoint limits together in regimes 7, 9, 10 and 11 on both suites. Regimes 9–11 also missed the shared sensitivity target. The table below uses development rates and zero-based regime numbers.\n
| Regime | Private | Shared | False discovery | Altered bins | Breakpoints |
|---|---|---|---|---|---|''')
for i in range(12):
    values=vec(read('strong_competent_baseline'),f'panel {i}')
    out(f'| {i} | '+' | '.join(f'{v:.7f}' if v<=cap else f'**{v:.7f}**' for v,cap in zip(values,limits['worst']))+' |')
p=Path('A-REPORT.md')
p.write_text(p.read_text().split('## Reproducibility')[0].rstrip()+'\n\n'+'\n'.join(notes)+'\n')
