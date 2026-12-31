from pathlib import Path
import ast,re,json,collections,hashlib
dir=Path('results')
task=Path('../../tasks')/Path.cwd().name
limits = (task/'tests/verify.py').read_text()
pool,worst = [ast.literal_eval(x) for x in re.findall('(?:POOLED|WORST) = np.array\\((.*)\\)',limits)]
def read(file):
    s=(dir/file).read_text()
    def vals(key):
        return list(map(float,re.search(key+r' \[([^\]]+)\]',s).group(1).split()))
    def field(key):
        return re.search(key+' ([^\\s]+)',s).group(1)
    return dict(mean=vals('mean'),worst=vals('worst'),digest=field('digest'),t=float(field('elapsed')),mb=int(field('peak'))/2**20,
                reward=int(field('reward')),coverage=float(field('coverage')),deviation=float(field('deviation')),
                fail=collections.Counter(i for i,j in ast.literal_eval(s.split('regime failures ')[1].splitlines()[0])))
names=['Omission','Spill','Branch omission','Surface mm','Local volume']
runs=[read(f) for f in ('dev1','dev2','stress1','stress2')]
assert all(r['reward']==1 for r in runs)
assert all(runs[i]['digest']==runs[i+1]['digest'] for i in (0,2))
print('## Dual locks\n')
print('Headroom is 100 × (1 − error / ceiling). Worst means the maximum after dividing each regime mean by its acquisition factor (one for local volume). All five metrics use upper bounds.\n')
print('|Lock|Error|Ceiling|Development|Margin|Independent|Margin|\n|---|---|---:|---:|---:|---:|---:|')
for key,lim in [('mean',pool),('worst',worst)]:
    for i,name in enumerate(names):
        x,y=runs[0][key][i],runs[2][key][i]
        l=lim[i]
        print(f'|{key}|{name}|{l}|{x:.7f}|{100*(1-x/l):.2f}%|{y:.7f}|{100*(1-y/l):.2f}%|')
print('\n## Execution\n')
print('|Run|Seconds|Peak MiB|Minimum centreline capture|Maximum surface excursion mm|Reward|\n|---|---:|---:|---:|---:|---:|')
for key,r in zip(('Development 1','Development 2','Independent 1','Independent 2'),runs):
    print(f"|{key}|{r['t']}|{r['mb']:.2f}|{r['coverage']:.6f}|{r['deviation']:.6f}|1.0|")
print(f"\n600 seconds gives {600/max(r['t'] for r in runs):.2f}× the slowest measured verification time. Peak is the container memory.peak counter. No GPU. The acquisition limit is 30 including seed and both suites use the full budget on some cases. All cases meet the discrete protocol, seed and six-connectivity requirements. Hard geometry limits are 95% centreline capture and 5.3 mm excursion.\n")
for i,key in [(0,'Development'),(2,'Independent')]:
    print(f"* {key} ordered binary mask SHA-256, identical in both runs, `{runs[i]['digest']}`")
print('\n## Wrong controls\n')
print('|Control|Omission|Spill|Branch omission|Surface mm|Local volume|Failed regimes|With ≥2 failures|Reward|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for file in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline'):
    r=read(file)
    assert r['reward']==0
    double=[i for i,n in r['fail'].items() if n>=2]
    print('|'+file+'|'+''.join(f'{v:.7f}|' for v in r['mean'])+f"{len(r['fail'])}|{len(double)}|0.0|")
assert len(double)>=4
print('\nStrong baseline regime indices with at least two simultaneous failures are '+', '.join(map(str,double))+'. See results/strong_competent_baseline for every failing (regime, metric) pair in zero-based order. All control logs under results include the actual reward file value.')
