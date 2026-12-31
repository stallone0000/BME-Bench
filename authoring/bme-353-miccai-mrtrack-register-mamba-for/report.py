from pathlib import Path
import json,re,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def read(name):
    lines=(a/'logs'/name).read_text().splitlines()
    result=next((json.loads(s) for s in lines if s.startswith('{')), {})
    result.update(sec=int(lines[-3].split('=')[1]),peak=int(lines[-2]),reward=float(lines[-1]))
    return result
def limits(name):
    return ast.literal_eval(re.search(name+r' = np.array\((.+)\)',(t/'tests/verify.py').read_text()).group(1))
def counts(run):
    return [sum(v>l for v,l in zip(row,limits('WORST'))) for row in run['scores']]
def line(*args):
    print('|',' | '.join(map(str,args)),'|')
def fmt(row):
    return [f'{v:.6f}' for v in row]
names=['Tip','Tail','Displacement','Forecast','Transverse']
suites=['dev1','dev2','fresh1','fresh2','blind1','blind2','regression']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
results={name:read(name) for name in suites+controls}
for name in suites:
    assert results[name]['reward']==1
for name in controls:
    assert results[name]['reward']==0
for suite in ('dev','fresh','blind'):
    assert results[suite+'1']['digest']==results[suite+'2']['digest']
print((a/'design.md').read_text())
print('## Measurements\n')
print('The dev seed is 3587801, the stress seed is 187862785 and the earlier fresh seed is '+(a/'fresh-seed').read_text().strip()+'. Only the seed changes. Each seed regenerates tissue fields, trajectory parameters, distractors, dropout timing, speckle and batch permutations. Scores are in mm. Margin is 100 × (limit − measured) / limit. The worst column uses the maximum over all conditions separately for each loss.\n')
line('Lock','Axis','Limit','Dev','Margin','Stress','Margin','Earlier fresh','Margin','Regression','Margin')
line(*['---']*11)
for lock,values in [('pool',limits('POOL')),('worst',limits('WORST'))]:
    for i,l in enumerate(values):
        row=[lock,names[i],l]
        for s in ['dev1','blind1','fresh1','regression']:
            v=results[s][lock][i]
            row.extend([f'{v:.6f}',f'{100*(1-v/l):.2f}%'])
        line(*row)
print('\nAll seven oracle runs passed the scanner, shape, finite output, initialization, image bounds, step and lead checks with zero violations. Each run covers 18,432 predictions including 192 initializations, 18,240 transitions and 18,048 scored forecasts. The 7 and 11 mm marker limits are hard constraints enforced by projection. No accuracy margin is assigned to a binary invariant.\n')
line('Run','Reward','Verifier s','600 s / runtime','Peak MiB','SHA-256 of prediction bytes')
line(*['---']*6)
for s,r in results.items():
    line(s,r['reward'],r['sec'],f"{600/r['sec']:.2f}×",f"{r['peak']/2**20:.2f}",r.get('digest','no output'))
print('\nRuntime uses the shell seconds counter around tests/test.sh. Memory is cgroup memory.peak after verification, including the worker. There is no GPU allocation. Detailed raw logs are in logs/.\n')
print('## Wrong controls\n')
line('Control','Reward',*names,'Pooled failures','Regimes failing ≥2 limits')
line(*['---']*9)
for s in controls:
    r=results[s]
    if 'scores' in r:
        line(s,r['reward'],*fmt(r['pool']),sum(v>l for v,l in zip(r['pool'],limits('POOL'))),sum(c>=2 for c in counts(r)))
    else:
        line(s,r['reward'],*['—']*5,'interface failure','—')
print('''
The untouched starter fails at the unimplemented head. The standalone control installs a separate Gaussian peak tracker without extending the supplied head. The worker never dispatches to that program. The static control uses the full image head with peak localization, a bounded step and a held forecast. The strong control uses the earlier reference image head, including template contrast, echo history and directional shaft support. It fits 29 confidence-weighted harmonic regressions over a sliding window, uses residual-based model averaging, transverse drift and confidence-dependent spatial gating, and refines peak locations by a local soft centroid. Both numerical controls obey marker limits and finish all frames.

## Condition scores

Conditions follow REGIMES in tests/phantom.py from slow guided strokes to faster manually modulated motion. All pool and condition comparisons use raw values. Displayed numbers are rounded.
''')
for s in ['dev1','blind1','fresh1','regression',*controls[2:]]:
    print('###',s,'\n')
    line('Condition',*names,'Failed limits')
    line(*['---']*7)
    for i,(row,n) in enumerate(zip(results[s]['scores'],counts(results[s]))):
        line(i+1,*fmt(row),n)
    print()
print('The results establish failure of these controls on the fixed suite. No blind frontier-agent trial or clinical validation is claimed.')
