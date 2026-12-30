from pathlib import Path
import json,ast,re
seed=json.loads(Path("seed_spec.json").read_text())
t=Path.cwd().parents[1]/'tasks'/seed['task_id']
g=(t/'tests/grade.py').read_text()
pool,cap=[ast.literal_eval(v) for v in re.findall(r' = np.array\((\[.*?\])\)',g)]
def read(name):
    lines=Path(name+'.log').read_text().splitlines()
    data={r.split()[0]:list(map(float,r.split()[1:])) for r in lines if r.strip() and r.split()[0] in ['mean','max','seconds']+[str(i) for i in range(12)]}
    return data,float(lines[-2]),int(lines[-1])
def values(lst):
    return ' | '.join(f'{x:.7g}' for x in lst)
def margins(lst,bound):
    return [100*(1-x/y) for x,y in zip(lst,bound)]
def heads(lst,bound):
    return ' | '.join(f'{x:.2f}%' for x in margins(lst,bound))
profiles=ast.literal_eval((t/'tests/phantom.py').read_text().split('PROFILES = ')[1].split('def case')[0].strip())
def normalized(d,i):
    z=d[str(i)].copy()
    z[1]/=(profiles[i][2]*.25/.02)**.25
    return z
def fail(d):
    return {i:''.join(k for k,v,c in zip('FMCESU',normalized(d,i),cap) if v>c) for i in range(12)}
def rows(d):
    return '\n'.join(f'| {i} | {values(d[str(i)])} | {fail(d)[i] or "pass"} |' for i in range(12))
def fmt(d):
    return '\n'.join(f'| {k} | {values(d[k])} |' for k in ('mean','max'))
table='| Regime | F | M | C | E | S | U | Missed individual limits |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
bounds='| Suite | F | M | C | E | S | U |\n|---|---:|---:|---:|---:|---:|---:|\n'
doc = """# Role A verification

## Scope and integration

CPU inference is sufficient on the shared ARM64 neuro-signal base. The seed's suggested GPU slot is unused. No external packages, data, learned weights, human EEG, training runs or services. See PROVENANCE.md for the exact source crosswalk and redistribution caveat. There was no B or C report on entry.

This is a receiver and uncertainty-propagation extension of the dual-branch decoder. A 24-second 128 Hz phantom has 64 voltage channels, eight time-varying lateral and background cortical components, a bursty frontal field and common 50 Hz interference. Independent cap layouts, moving attention, packet jitter, sensor losses, impedance changes and partial electrolyte bridges separate the twelve profiles. Each recording has 96 packets per bank and 45 scored one-second half-overlap windows. The clinical motivation is contact monitoring before auditory decoding. The simulator and numerical limits are engineering tests, with no patient safety or diagnostic claim.

The fixed portion of circuit.py carries the upstream membrane charge, channel coactivity kernel, gated projections, parallel scale shuffle, guidance pool and two-pass forward graph. Standard torch layers implement the inference-only wrappers. The receiver methods live inside that same DualBlock. A fresh process invokes both for every recording. The evaluator fingerprints the instrument and driver before calling the candidate, validates array size, type, finiteness, amplitude and centering, and replays all nine histories on its own frozen block. A separate executable never supplies answers. This is ordinary same-container Harbor verification, without a hostile-code security sandbox.

Mechanical coupling experiment on development recording 1, from `./coupling`. Keeping the spatial input fixed while scaling only the spectral montage by 0.15 produced the following measurements.

```
"""+Path('coupling.log').read_text()+"""```

The oracle aligns banks in a regularized source basis, alternates likelihood-based packet clock corrections with eight-state contact smoothing, and solves a time-varying banded second-order Gaussian inverse problem. It temporarily limits ocular evidence to avoid confusing frontal bursts with changes in contact. Transposed triangular solves produce correlated antithetic paths. The temporal mean alone loses the distribution needed at threshold crossings. Overcalling bad electrodes raises F, while undercalling them raises M. Excessive smoothing or excessive spread degrades the entropy, event and fused predictions.

## Calibration and determinism

The first two-state prototype left less than 6% separation against local temporal weighting. The final model includes persistent spatial bridges and contact monitoring. The static and strong controls face the same interface and limits. Single-record preliminary draws (71904317 and 88470136) passed, but the largest missed-contact loss varied enough to miss the 15% margin. The final design averages two independent recordings per regime and scales the individual M ceiling by the fourth root of the refresh rate relative to 0.02. The two development seeds are 218363 and 71904317. A subsequent paired draw (59120873 and 130806827) initially failed spectral fidelity on a blink. The oracle now temporarily shrinks fast innovations during the ocular burst and accounts for uncertainty in the spatial transfer of each contact. No limits were changed for the fix. The fresh independent test uses 4062140 and 75748094. Each pair is generated in one verifier run. Clean held-out draws change all random innovations, electrode layouts, timing and contact realizations. Thresholds are inclusive. Headroom is 100 times (limit minus loss) divided by limit. Individual headroom uses the largest loss in each column across the twelve regimes. In the individual cap and max rows only, M is expressed as M/r as defined by the contract. Control tables show raw M. Percentages below use unrounded measurements.

"""
trial,score,_=read("challenge")
assert score==1
doc+="The previously failing pair now passes, with regime 3 entropy error "+format(trial['3'][3],'.7g')+" versus 0.001732396 before the change. That additional regression run is outside the two final evaluation pairs. Its worst entropy margin was 11.28%, with pooled M and E margins of 24.99% and 24.60%. This illustrates residual between-draw variability. Independent small-array checks in ./check_math gave a maximum dense normal equation residual of 1.78e-15 and maximum contact posterior difference of 3.33e-16 against exhaustive enumeration.\n\n"
doc+=bounds+f'| Pooled caps | {values(pool)} |\n| Individual caps | {values(cap)} |\n'
timing=[]
for name,label in [('final','Dev 218363'),('blind','Independent 4062140')]:
    d,r,p=read(name+'1')
    b,s,q=read(name+'2')
    assert r==s==1 and all(d[k]==b[k] for k in d if k!='seconds')
    d['max']=[max(col) for col in zip(*(normalized(d,i) for i in range(12)))]
    for key,limit in [('mean',pool),('max',cap)]:
        print(label,key,heads(d[key],limit))
        doc+=f'| {label} {key} | {values(d[key])} |\n| {label} {key} margin | {heads(d[key],limit)} |\n'
        assert all(15 <= m <= 24 for m in margins(d[key],limit))
    for i,res,mem in [(1,d,p),(2,b,q)]:
        sec=res['seconds'][0]
        timing.append(f'| {label} run {i} | 1.0 | {sec:.3f} | {600/sec:.1f}× | {mem/2**20:.1f} |')
        assert sec < 120 and mem<=3*2**30
doc+="""
Within each suite the two runs match exactly in all 72 regime cells. Cgroup memory.peak includes the receiver and grader. GPU use is zero. Each run meets the discrete requirements of 24/24 valid outputs, eight centered paths, two receiver methods, all 72 regime locks and all six pooled locks. Hard constraints have no percentage relaxation.

| Clean run | Reward | Grader seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---:|---:|
"""+'\n'.join(timing)+'\n'
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=read(controls[-1])[0]
count=sum(len(v)>=2 for v in fail(strong).values())
assert count>=4
doc+="""
## Negative controls

| Control | Reward | Result |
|---|---:|---|
"""
for name,reason in zip(controls,['Unmodified class raises at restore.','A separate pseudoinverse solves its calibration check. The required method is still absent.','Static mean-field, dropout-aware spatial ridge with prior contact reporting and a point prediction.','Calibrated mixture, 23-sample robust local likelihood, packet alignment and joint clock refinement, full banded dynamic inverse, correlated posterior ensemble.']):
    d,r,_=read(name)
    assert r==0
    if 'mean' in d:
        reason+=' Pooled failures '+''.join(k for k,v,c in zip('FMCESU',d['mean'],pool) if v>c)+f'. {sum(bool(v) for v in fail(d).values())}/12 regimes exceed individual bounds.'
    doc+=f'| {name} | {r:.1f} | {reason} |\n'
doc+=f'\n**{count} regimes exceed at least two individual bounds for the strong baseline.** The logs retain full precision. A-STATUS counts regimes failing at least two axes. These controls establish discrimination only for the tested methods. No frontier-agent solve rate was measured.\n\n'
for name in controls[2:]:
    d=read(name)[0]
    doc+='### '+name+'\n\n'+table+rows(d)+f'\n| Pooled | {values(d["mean"])} | |\n\n'
point,score,_=read('point')
assert score==0
doc+="### Additional ablation\n\nKeeping the full reference mean and contact estimator but repeating the mean eight times gives reward 0.0. Pooled event loss is "+format(point['mean'][4],'.7g')+" and fusion loss is "+format(point['mean'][5],'.7g')+". This isolates the effect of the spike uncertainty requirement. This extra ablation is outside the four required controls.\n"
doc+="""
## Reproduction

From this directory, use `./run build`, `./run oracle`, `./run oracle 4062140` and `./run NAME` for each control. The run script pins the specified tag, disables networking, sets two CPUs, caps memory at 3 GiB and sets each BLAS and torch thread variable to two. Development runs invoke tests/test.sh. Stress runs use the same grade function with only the seed changed. Benchmark runs use the default development seed. Remove the temporary image after reproducing. No full Harbor agent trial was performed.

The contract fixes both clock origins and signs, duplicate and missing observations, initialization, units, all arrays, terminal guards, window order, tie behavior, exact pooling and hard gates. Only the tiny interface smoke fixture is public. PUBLIC-HANDOFF.md records the anonymity audit and public digests.
"""
Path('A-REPORT.md').write_text(doc)
out=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['asynchronous multibank EEG acquisition','switching electrode bridge and attenuation inference','dynamic source reconstruction','spiking spatial and spectral fusion','ensemble propagation through membrane resets'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
Path('A-STATUS.json').write_text(json.dumps(out,indent=2)+'\n')
