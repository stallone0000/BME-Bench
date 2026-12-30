from pathlib import Path
import json,re,ast
root=Path.cwd()
T=root.parents[1]/'tasks'/root.name
code=(T/'tests/judge.py').read_text()
def limits(key):
    return ast.literal_eval(re.search(key+r' = np.array\((\[.*?\])\)',code)[1])
pool=limits('POOL')
worst=limits('WORST')
physical=ast.literal_eval(re.search(r'maxima<=(\[.*?\])',code)[1])
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','ignore_graph']
suites=['dev1','dev2','fresh1','fresh2','holdout1','holdout2']
def data(n):
    lines=Path('runs/'+n+'.log').read_text().splitlines()
    obj=json.loads(next(l for l in lines if l.startswith('{')))
    assert len(obj['regimes'])==12 and len(obj['pooled'])==5
    assert obj['passed']==(lines[-4]=='1.0')==(n in suites)
    obj['worst']=[max(vals) for vals in zip(*obj['regimes'])]
    obj['violations']=[[i+1 for i,(x,l) in enumerate(zip(vals,worst)) if x>l] for vals in obj['regimes']]
    obj['axes']=sum(x>l for x,l in zip(obj['pooled'],pool))
    obj['two']=sum(len(v)>=2 for v in obj['violations'])
    obj['any']=sum(bool(v) for v in obj['violations'])
    obj['reward']=lines[-4]
    obj['elapsed']=int(lines[-3].split()[-1])
    obj['memory']=int(lines[-1])/2**20
    assert obj['memory']<3072
    return obj
allruns={n:data(n) for n in suites+[c+'1' for c in controls]}
dev=allruns['dev1']
fresh=allruns['fresh1']
hold=allruns['holdout1']
strong=allruns['strong_competent_baseline1']
assert strong['two']>=4 and strong['axes']>=2
for k in ['dev','fresh','holdout']:
    for key in ['pooled','regimes','maxima','passed','physical']:
        assert allruns[k+'1'][key]==allruns[k+'2'][key]
lines=[Path('intro.md').read_text()]
out=lines.append
out('Dev root 8127403. First independent root 3772941031. Additional independent root 65510131. Branches of the same deterministic phantom family are independent across suites. This checks new sessions and noise realizations, with no generalization claim about other simulators.')
out('\n| Run | Reward | Wall s | Peak MiB | Timeout multiple |\n|---|---:|---:|---:|---:|')
for n,v in allruns.items():
    sec=v['elapsed']
    assert sec<=120
    out(f"| {n} | {v['reward']} | {sec} | {v['memory']:.2f} | {600/sec:.1f}× |")
out('\nThe complete regime arrays, pooled results, hard maxima and pass flags match exactly in consecutive repeats on each suite. Both starter and solved smoke checks passed. Headroom is 100 × (ceiling − measurement) / ceiling. The regime rows take each column’s most adverse regime independently.')
out('\n| Axis | Ceiling | Dev | Headroom | Independent | Headroom | Holdout | Headroom |\n|---|---:|---:|---:|---:|---:|---:|---:|')
names=['Translation RMS','Field RMS','Angle MAE','Velocity RMS','Waveform']
for label,key,lims,cols in [('Pooled','pooled',pool,names),('Worst','worst',worst,names),('Hard','maxima',physical,['Coefficient','Translation','Angle','Velocity'])]:
    for i,(l,n) in enumerate(zip(lims,cols)):
        a,b,c=dev[key][i],fresh[key][i],hold[key][i]
        u,v,w=[100*(1-x/l) for x in (a,b,c)]
        if key=='pooled':
            assert 15<=w<=24
        if key in ('pooled','worst'):
            assert min(u,v)>=15 and max(u,v)<=24
        out(f'| {label} {n} | {l} | {a:.7f} | {u:.2f}% | {b:.7f} | {v:.2f}% | {c:.7f} | {w:.2f}% |')
out('\n## Control results\n')
out('Each control used the same final test.sh under Docker. Columns 1–5 are the pooled metrics in contract order. Failed regimes count any failed ceiling, then those with at least two failures.')
out('\n| Control | 1 | 2 | 3 | 4 | 5 | Physical | Pooled misses | Failed regimes | ≥2 axes | Reward |\n|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|')
for c in controls:
    v=allruns[c+'1']
    out('| '+c+' | '+' | '.join(f'{x:.7f}' for x in v['pooled'])+f" | {v['physical']} | {v['axes']} | {v['any']} | {v['two']} | {v['reward']} |")
out('''
* nop leaves the two original method bodies intact.
* standalone_bypass builds and exercises a complete alternative entry point with reference numerics. The untouched submission still gets the same reward and values as nop.
* decoupled_or_static uses a robust weighted ridge demixer, polynomial smoothing, zero cap shift and the full graph inverse.
* strong_competent_baseline uses the same bilateral initialization, nonlinear harmonic model, motion derivatives, nuisance elimination and graph inverse as the reference. It combines redescending weights, nine-frame information pooling, damped local updates, interpolation at low coverage and iterative cubic smoothing at three tuned bandwidths. It passes all hard physical bounds.
* ignore_graph keeps the reference front end but reads the tokens as coefficients. It tests whether the actual graph matters for joint reconstruction.
''')
out('| Regime (1-based) | Translation | Field | Angle | Velocity | Waveform | Strong misses by column |\n|---|---:|---:|---:|---:|---:|---|')
for i,(vals,miss) in enumerate(zip(strong['regimes'],strong['violations'])):
    out(f'| {i+1} | '+' | '.join(f'{x:.6f}' for x in vals)+' | '+(', '.join(map(str,miss)) or 'none')+' |')
out('''
## Contract review

The public specification fixes time origin, every axis and unit, side and harmonic order, cap sign, referencing with missing sites, phase periodicity, coefficient scaling, endpoint padding, graph precision, velocity differencing, FFT direction and bins, pooling hierarchy, hard limits, no event ties and inclusive comparisons. No validation data, patient recordings, public score implementation or hidden fixture seeds ship in the environment. The one smoke call only checks shapes, dtype and finiteness. PUBLIC-HANDOFF.md records the final content scan and digests.
''')
Path('A-REPORT.md').write_text('\n'.join(lines))
seed=json.loads(Path('seed_spec.json').read_text())
summary=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['moving-montage EEG source recovery','dual-depth spatial graph convolution','bilateral six-angle trajectory inversion','time and complex-spectrum waveform scoring'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong['any'],strong_baseline_multi_axis_failed_regimes=strong['two'])
Path('A-STATUS.json').write_text(json.dumps(summary,indent=2)+'\n')
