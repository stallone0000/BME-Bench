from pathlib import Path
import json,re
names=['full-bin error','length drift','next-depth change','support uncertainty']
suites=[231950,56374291,80320913]
caps=[.01155,.01195,.01315,.01105]
worst=[.0134,.01645,.01645,.0132]
def parse(name,expected):
    log=(Path('results')/(name+'.log')).read_text()
    assert 'reward='+str(expected) in log
    data=next((json.loads(s) for s in log.splitlines() if s.startswith('{')), {})
    data['mib']=int(re.search('memory_peak=(\\d+)',log)[1])/2**20
    return data
def violations(row,limits):
    return [n for n,x,c in zip(names,row,limits) if x>c]
def row(vals):
    return '| '+' | '.join(map(str,vals))+' |\n'
def scores(d):
    return d['pooled']+[max(col) for col in zip(*d['regimes'])]
oracles={}
runs=[]
for s in suites:
    pair=[parse(f'oracle-{s}-{j}',1.0) for j in (1,2)]
    assert all(pair[0][k]==pair[1][k] for k in ['pooled','regimes'])
    runs.extend(pair)
    oracles[s]=pair[0]
    print(s,[round(100*(1-v/c),2) for v,c in zip(scores(pair[0]),caps+worst)])
s='''# Role A engineering report

## Scope and hot path

The task audits the stability of a fixed nanopore caller under increasing read depth. It uses actual aligned human chromosome 20 observations from the pinned engine. The engineered problem is to retain an unweighted subset of resampling paths for downstream review. The prescribed support function is an engineering surrogate for neural inference. The benchmark concerns reproducibility within a read bin. It makes no claim of original molecule truth, clinical accuracy or performance of the published trained models. PROVENANCE.md records the seed repository's narrower role and the license.

In each of 200 windows, 192 read permutations give five nested depths and one shared full bin. The pipeline therefore evaluates 192,200 calls per suite. A window contains 18–48 whole spanning reads and 130–205 major sites plus insertion columns. Each of ten acquisition regimes has two stochastic crops from each of ten loci. The interval band, depth vector and strand-dependent arrival rate vary by regime. The realized sample can include repeats, entire deletion runs, mixed strand representation, and length-unstable alignments. The arrays contain neither read IDs nor BAM headers.

The original count postprocessor assigns parent depth and strand-specific deletion counts to packed minor sites. The solver implements the probability projection inside that encoder. The upstream haploid decoder then determines the symbols. Its new compression method must recover 40 diagnostics per path and keep exactly 32 distinct paths through all five depths. The same indices determine all four scores. A different subset per depth would erase the transition information. Only one tiny shape check is exposed.

A separate verifier process regenerates the evidence from read codes and independent ballot counts. It checks every gapped symbol and confidence, and every path's full diagnostic array. Its banded dynamic program independently measures global edit distances. No submitted score is trusted. A private cross-check matched the verifier and oracle on 400 random gapped panels, with a third full dynamic program for small widths. The verifier locks the original method prefixes and pipeline, requires both extensions, and launches the workspace only via the integrated entry point.

## Reference and mechanical controls

The CPU reference uses an edit frontier and joint optimization of centered, standardized diagnostic vectors. The search maintains incremental Gram products. It takes steepest exchanges, tests coupled disjoint pairs from a shortlist of 300 moves and perturbs converged designs between restarts. It retains the best design across 80 rounds. The reference has no regime labels, seed access or per-window lookup. Performance is empirical. No optimality or blind agent failure is asserted.

All controls were run against the shipped development seed in clean containers. The bypass installs a complete implementation in a separate directory and passes its own smoke check. The static control keeps a stratified sample ordered by mean whole-bin edit distance. The strong control shares the reference's exact numerical front end and uses all 40 standardized coordinates. It performs 96 starts with seeded greedy completion and exhaustive best-improving single exchanges until convergence. This isolates selection quality from interface or diagnostic errors.

| Control | Full | Length | Change | Support | Regimes over ≥1 / ≥2 local limits | Reward |
|---|---:|---:|---:|---:|---:|---:|
'''
for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    d=parse(n,0.0)
    if 'pooled' not in d:
        s+=row([n,'missing extension','—','—','—','unscored','0.0'])
        continue
    fails=[violations(x,worst) for x in d['regimes']]
    counts=[sum(len(v)>=k for v in fails) for k in (1,2)]
    s+=row([n]+[f'{v:.9f}' for v in d['pooled']]+[f'{counts[0]} / {counts[1]}','0.0'])
assert counts[1]>=4 and len(violations(d['pooled'],caps))>=2
s+='\nThe strong baseline exceeded pooled limits for '+', '.join(violations(d['pooled'],caps))+'. Regime IDs are one-based below.\n\n'
s+='| Regime | Full | Length | Change | Support | Missed local limits |\n|---|---:|---:|---:|---:|---|\n'
for j,x in enumerate(d['regimes']):
    s+=row([j+1]+[f'{v:.9f}' for v in x]+[', '.join(fails[j]) or 'none'])
s+='''
## Reproducibility and limits

Harbor 0.28.0 parsed task.toml locally. Docker built the specified development tag from the authorized ARM64 image. The private trial script runs with network disabled, two CPUs, four thread environment limits of two, no GPU and a 3 GiB container ceiling. The verifier pins its numerical libraries to one thread. The private seed substitution changes only the generator argument in a disposable copy of the verifier. The solver stays unchanged. Every pair below had identical pooled and per-regime results at full precision.

The first seed is shipped. The second independently resampled windows, read sets and paths after the algorithm was fixed. The final seed was reserved until after both the algorithm and thresholds were fixed. All suites use the same underlying empirical tiles, so this tests resampling generalization within a dataset.

| Seed | Run | Grade seconds | Peak MiB | Reward |
|---|---:|---:|---:|---:|
'''
for i,d in enumerate(runs):s+=row([suites[i//2],1+i%2,f"{d['seconds']:.3f}",f"{d['mib']:.2f}",'1.0'])
s+='\nGrade times include the integrated solver and reference checks. They exclude image startup, the initial native build and the smoke check. The largest measured grading time gives %.1f× headroom against 600 seconds. Peak memory comes from cgroup memory.peak.\n'%(600/max(d['seconds'] for d in runs))
s+='''
The margin for a lower-is-better score is 100 × (limit − observed) / limit. Each cell shows the score followed by this percentage. The second local limit applies jointly to length and change through their maximum.

| Axis | Limit | Dev | Stress | Held out |
|---|---:|---:|---:|---:|
'''
for i,(label,c) in enumerate(zip(names+['worst full','worst length or change','worst support'],caps+[worst[0],worst[1],worst[3]])):
    vals=[]
    for o in oracles.values():
        v=scores(o)
        value=(v[:5]+[max(v[5:7]),v[7]])[i]
        vals.append(f'{value:.8f} ({100*(1-value/c):.2f}%)')
    s+=row([label,c]+vals)
s+='''
The two middle regime tests use the same ceiling. For transparency, the separate maxima follow.

| Seed | Maximum length | Maximum change |
|---|---:|---:|
'''
for seed,o in oracles.items():s+=row([seed]+[f'{v:.8f} ({100*(1-v/worst[1]):.2f}%)' for v in scores(o)[5:7]])
s+='''
Discrete gates have no slack. Every window required the exact call grid, all confidence and diagnostic errors within 1e-8, and exactly 32 valid unique path IDs. Each successful run passed 200 of 200 windows. Full score vectors and control failures are retained in results/. To repeat from this directory, build the task environment under the required tag then run ./trial oracle 231950 or replace oracle with the control name. The temporary tag is removed after verification.
'''
Path('A-REPORT.md').write_text(s)
