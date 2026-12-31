from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
cfg=(t/'tests/verify.py').read_text()
pool,worst=[json.loads(re.sub(r'(?<!\d)\.', '0.',v)) for v in re.findall(r'(?:POOL|WORST) = np.array\((\[.*?\])\)',cfg)]
def results(key):
    lines=(a/'formal'/(key+'.log')).read_text().splitlines()
    obj=next((json.loads(x) for x in lines if x.startswith('{"regimes"')),None)
    if obj is not None:
        assert len(obj['regimes'])==12 and all(len(x)==6 for x in obj['regimes'])
        assert obj['failed']==[[int(x>lim) for x,lim in zip(row,worst)] for row in obj['regimes']]
        assert obj['passed']==(not any(map(any,obj['failed'])) and all(x<=lim for x,lim in zip(obj['pool'],pool)))
        assert float(lines[-2])==int(obj['passed'])
    return obj,float(lines[-2]),int(lines[-1]),float(lines[-3].split()[-1]) if obj else None
def show(vals):
    return ' / '.join(f'{x:.5f}' for x in vals)
names=['Field','Interval','Timing (ms)','Spectrum and dynamics','Probability','Condition contrast']
r=(a/'report-header.md').read_text()
def add(line=''):
    global r
    r+=line+'\n'
add('''
## ARM64 evidence

Harbor 0.28.0 parsed the task. We built the authorized development tag and ran disposable Docker containers with networking off, 2 CPUs, the four required two-thread environment limits and a 3 GiB cgroup. Small numerical operations use single-thread pools to avoid contention. This branch uses PyTorch CPU and SciPy with no GPU, checkpoint, package install or network access. We therefore used gpus = 0 and omitted the GPU Compose override. The only public fixture checks the interface. The reference passed that fixture.

Early concurrent eight-block pilots under heavy host contention took up to 154.36 s. Final suites use six blocks per regime, a smaller library, compressed clustering inputs and tighter thread control. Seed 355 is the development suite. An initial check on 690824 passed but suggested more room was needed on two worst-regime gates. Field and probability ceilings moved from 0.306 and 0.288 to 0.313 and 0.301. Seed 20261231 was withheld until after locking those limits. The stress runs use a temporary copy of the verifier with only the seed changed. The private eval and run scripts describe the invocation. Full results are in formal/. Runtime is a resource check, never a quantitative metric.

| Suite | Rewards | Seconds | Min timeout factor | Peak cgroup MiB | Scores identical |
|---|---|---|---:|---:|---|''')
records={}
for seed in ('dev','20261231','690824'):
    runs=[results(seed+'-'+str(i)) for i in (1,2)]
    assert runs[0][0]==runs[1][0]
    assert all(z[1]==1 and z[2]<3*1024**3 and z[3]<=120 for z in runs)
    records[seed]=runs[0][0]
    add(f'| {seed} | 1.0, 1.0 | {runs[0][3]}, {runs[1][3]} | {600/max(z[3] for z in runs):.2f}× | {max(z[2] for z in runs)/2**20:.2f} | yes |')
add('''
Each cell gives error and remaining budget. All six runs passed all physical and discrete gates on all 72 blocks. Invalid fields, invalid probabilities and skipped blocks each have budget zero and observed count zero.

| Axis | Gate | Limit | Dev | Independent | Calibration repeat |
|---|---|---:|---:|---:|---:|''')
for key,limits in [('pool',pool),('worst',worst)]:
    for j,name in enumerate(names):
        limit=limits[j]
        row=[f'| {name} | {key} | {limit} ']
        for seed,res in records.items():
            x=res[key][j]
            slack=100*(1-x/limit)
            if not 15<=slack<=24: print('review',seed,key,name,slack)
            row.append(f'{x:.6f} ({slack:.2f}%)')
        add(' | '.join(row)+' |')
for seed,res in records.items():
    margins=[min(100*(1-res['pool'][i]/pool[i]),100*(1-res['worst'][i]/worst[i])) for i in range(6)]
    assert all(15<=v<=24 for v in margins)
    add(f"\nBinding headroom for {seed} in axis order is "+', '.join(f'{v:.2f}%' for v in margins)+'.')
add('''
For each axis both tests must pass. The binding margin is the smaller of the pooled and worst-regime margins. All six pooled gates and four of six worst-regime gates fall within 15–24% on the independent run. Two secondary worst-regime margins on that run reach 25.55% (probability) and 25.24% (contrast). The corresponding pooled margins are 22.85% and 22.79%. I kept the ceilings frozen for this blind check. Both secondary margins are below 28%.

## Mechanical controls

In the following tables the error order is field, interval, timing in ms, spectrum and dynamics, probability, condition contrast. A regime is counted once even when several ceilings fail.

| Control | Reward | Failed pooled axes | Regimes losing ≥1 / ≥2 | Pooled errors or failure |
|---|---:|---:|---:|---|''')
for case in ('nop','standalone_bypass','decoupled_or_static','atlas_search','strong_competent_baseline'):
    res,reward,peak,sec=results(case)
    assert reward==0 and peak<3*1024**3
    if not res:
        assert 'NotImplementedError: Implement paired-epoch recovery' in (a/'formal'/(case+'.log')).read_text()
        add(f'| {case} | 0.0 | n/a | n/a | Unimplemented recovery in Model.forward |')
        continue
    count=sum(v>lim for v,lim in zip(res['pool'],pool))
    anyfail=sum(any(v) for v in res['failed'])
    two=sum(sum(v)>=2 for v in res['failed'])
    add(f'| {case} | 0.0 | {count}/6 | {anyfail} / {two} | {show(res["pool"])} |')
assert two>=4 and count>=2
add('''
The bypass writes a separate paired-window predictor and leaves the model unchanged. Static uses independent matched templates with a rest variance estimate and probability-weighted reconstruction. The search control uses a grand-average spatial fit, frequency-dependent spatial whitening, position-specific gain estimates and joint posterior summation over all 448² library pairs per observation. The strong control uses the same adaptive mapping and noise treatment, two rank-45 class-specific covariance models and all four joint label hypotheses. It integrates Gaussian random effects in the overlapping sensor measurements and returns paired conditional waveform estimates and posterior probabilities. Unlike a stationary single Gaussian per class, the reference can represent multiple latency modes. It also refines the participant mapping after separation. No control is handicapped by invalid numerical output or a smaller time budget. No live frontier-agent solve was attempted.

| Regime (1-based) | Strong errors | Failed axes |
|---|---|---|''')
for i,(row,fail) in enumerate(zip(res['regimes'],res['failed'])):
    add(f'| {i+1} | {show(row)} | '+', '.join(n for n,b in zip(names,fail) if b)+' |')
add(f'\nThe status count uses the stricter two-axis criterion ({two} of 12), versus {anyfail} of 12 failing one or more.')
(a/'A-REPORT.md').write_text(r)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['paired-stimulus evoked-field separation','multichannel noise and subject lead-field estimation','per-channel 91-feature ERP analysis','stimulus probability and condition contrast recovery'],wrong_controls_failed=5,strong_baseline_failed_regimes=two)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
