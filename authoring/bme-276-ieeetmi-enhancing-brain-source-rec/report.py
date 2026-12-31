from pathlib import Path
import ast, json, re
a=Path(__file__).parent.resolve()
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
axes=['Current','Direction','Transport','Peak','Field']
pool=[.247,.0398,2.09,.277,.0595]
bands=[[.25,.043,2.06,.306,.063],[.34,.054,3.36,.350,.082]]
cases=ast.literal_eval((t/'tests/phantom.py').read_text().split('CASES = ')[1].split('\n\n')[0])
which=[i in [0,4,5,7,10] for i in range(12)]
def parse(name):
    s=(a/(name+'.log')).read_text()
    rows=[list(map(float,v.split())) for v in re.findall(r'^\d+ \[([^\]]+)\] over',s,re.M)]
    assert len(rows)==12,name
    means=[sum(x)/12 for x in zip(*rows)]
    ratios=[[x/c for x,c in zip(row,bands[b])] for row,b in zip(rows,which)]
    maxima=list(map(max,zip(*ratios)))
    fail=[[k for k,v in enumerate(row) if v>1] for row in ratios]
    ok=all(x<=c for x,c in zip(means,pool)) and max(maxima)<=1
    assert ('reward 1.0' if ok else 'reward 0.0') in s
    return rows,means,maxima,fail, float(re.search(r'seconds ([\d.]+)',s)[1]),int(s.splitlines()[-1])
def values(v):
    return ' / '.join('%.6f'%x for x in v)
def failures(f):
    return ', '.join(axes[j] for j in f) or 'none'
static='decoupled_or_static'
strong='strong_competent_baseline'
names=['dev1','dev2','validation1','validation2']
result={k:parse(k) for k in names+[static,strong]}
assert all(result[i][0]==result[j][0] for i,j in zip(names[::2],names[1::2]))
assert all(result[k][4]<120 and result[k][5]<3*1024**3 for k in result)
lines=[]
p=lines.append
p('''# Role A verification report

## System and scope

This CPU benchmark reconstructs signed single-event 3D EEG currents from actual free-orientation BEM lead fields. Each suite includes 5,376 instantaneous source maps. The two heads have 599 and 531 in-mask locations. With at most 61 observations per event and three moment components per location, matching observed scalp voltage alone leaves an underdetermined source problem. Session-wide amplifier and conductivity errors interact with unknown event widths and directions. Spatially concentrated estimates risk peak bias, large spreads cost transport, and matching contact transients incurs clean field error.

The upstream 0.05-loaded inverse, pseudo-source lift, padded mask, spatial processing and vector gather run on the scored path. The oracle uses the inverse volume as its only observation of the noisy field. It takes the full-column-rank transform back to observation coordinates for likelihood evaluation. It builds masked multiscale spatial responses, estimates sparse channel innovations and alternates robust conditional dipole estimates with shared gain, field-mixture and extent-prior updates. If the spread of relative gain updates exceeds 0.008 after four updates, the fit continues for up to four additional iterations. The original attention kernel combines candidate 3D maps. This replaces the cost of training a convolutional encoder/decoder with a deterministic session-learned prior. No pretrained, external or clinical data is fetched. See PROVENANCE.md for the departures from training and full transport.

The private check-path.py comparison against the pinned checkout produced identical lift, gather and forward tensors on both geometries. Relative filter differences were 4.33e−14 and 4.24e−14 on 40-site slices using the same global convergence rule. The attention class matches the original source. The verifier checks both fixed source prefixes, rejects untouched suffixes and copies only the two editable modules into the worker directory. A separate worker receives observations and returns fixed-size binary arrays. The parent scores against undisclosed truth. These checks enforce normal benchmark integration, without claiming isolation against a privileged hostile container user.

## Reproduction

The run helper builds the specified ARM64 dev tag. It uses automatic container removal, offline networking, two CPUs, two threads for each requested library, and a 3 GiB cgroup cap including swap. The base contains the CPU scientific stack. The Harbor task parser accepted the configuration. Docker runs used the task's actual solution and grader. No Harbor agent trial was run.
''')
hold=(a/'final-seed').read_text().strip()
p(f'Development seed 276303. The preliminary stress seeds 2049665592, 202074993 and 1029768689 informed the two-band calibration. A separate stress test on seed 1887457144 exposed slow convergence. The revised oracle retained the same limits. See CALIBRATION.md and regression.log. The final holdout seed {hold} was drawn independently after this repair. The holdout wrapper changes just the seed in grade.py in memory and reads its exit code. The same solution runs from a clean image each time. Every regime metric matched across consecutive runs to all 12 logged decimal places.\n')
p('''```sh
./run build
./run python3 smoke.py
./run bash /controls/measure oracle
./run bash /controls/measure oracle "$(cat final-seed)"
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline
do
    ./run bash /controls/measure "$c"
done
```

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|''')
for n in names+[static,strong]:
    _,_,_,_,sec,mem=result[n]
    p(f'| {n} | {float(n in names)} | {sec} | {600/sec:.2f}× | {mem/2**20:.2f} |')
p('''
## Continuous and hard gates

Headroom is 100 × (1 − error / ceiling). The second lock uses the maximum ratio over all sessions to each session’s applicable ceiling. Every individual comparison is required. The worst column reports the most demanding session on each axis. The binding margin per metric is the smaller of its pooled and worst-session margins. Transport is in mm. Other errors are dimensionless.

| Axis | Pooled limit | Dev mean | Dev margin | Holdout mean | Holdout margin | Dev worst margin | Holdout worst margin |
|---|---:|---:|---:|---:|---:|---:|---:|''')
margins=[]
binding=[]
for j,axis in enumerate(axes):
    r=[result[k] for k in names[::2]]
    means=[v[1][j] for v in r]
    m=[100*(1-x/pool[j]) for x in means]+[100*(1-v[2][j]) for v in r]
    margins.extend(m)
    binding.extend([min(m[0],m[2]),min(m[1],m[3])])
    p(f'| {axis} | {pool[j]} | {means[0]:.7f} | {m[0]:.2f}% | {means[1]:.7f} | {m[1]:.2f}% | {m[2]:.2f}% | {m[3]:.2f}% |')
p(f"\nThe five binding margins span {min(binding):.2f}% to {max(binding):.2f}% across both suites. All pooled margins and four of five worst-session margins fall within 15–24% on both suites. The holdout direction ceiling has 24.88% worst-session headroom. Its pooled check binds at 22.63%. Neither the oracle nor the ceilings were changed after this draw. The separate slow-convergence regression passed in 49.32 s, with current error in session 10 dropping from 0.326636 to 0.190895.")
p('''
Hard gates have no percentage margin. Each repeat passed both file checks, 12/12 session interfaces, 5,376/5,376 finite maps with Frobenius norm in [0.05,4], 60/60 local comparisons and 5/5 pooled comparisons. All verification runs used zero GPU slots.

## Wrong controls

The unchanged starter and the separate minimum-norm script failed the integration check. The static control applies a fixed 3D smoothness scale to the inverse and normalizes its strength. The competent comparator performs a global 11-scale, free-orientation subspace search, keeps 48 candidates, performs six robust Cauchy reweightings per candidate, uses the known amplitude support, repairs contact outliers, and updates session gains and material interpolation over five global iterations. Both numerical controls produced valid maps in all sessions.

| Control | Reward | Pooled errors in axis order | Failed pooled axes | Failed sessions | Sessions failing at least two axes |
|---|---:|---|---|---:|---:|''')
for n in ['nop','standalone_bypass']:
    s=(a/(n+'.log')).read_text()
    assert 'unmodified starter' in s and 'reward 0.0' in s
    p(f'| {n} | 0.0 | integration rejection | n/a | n/a | n/a |')
for n in [static,strong]:
    _,means,_,fail,_,_=result[n]
    count=sum(bool(x) for x in fail)
    multi=sum(len(x)>=2 for x in fail)
    pooled=[j for j in range(5) if means[j]>pool[j]]
    assert multi>=4 and len(pooled)>=2
    p(f'| {n} | 0.0 | {values(means)} | {failures(pooled)} | {count} | {multi} |')
p('''
## Session evidence

Tuples in the second column give head, channels, field fraction, gain log spread, minimum and maximum width in mm, SNR bounds in dB, minimum and maximum number of contact faults and relative noise spread. The five scores are current, direction, transport, peak and field. All indices start at zero.

| Session | Parameters | Band | Dev oracle | Holdout oracle | Competent baseline | Competent failures |
|---:|---|---|---|---|---|---|''')
for i,c in enumerate(cases):
    p(f'| {i} | {c} | {"AB"[which[i]]} | '+ ' | '.join(values(result[k][0][i]) for k in ['dev1','validation1',strong])+f' | {failures(fail[i])} |')
print('counts',count,multi,'margins',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<28 and max(binding)<=24
assert sum(x>24 for x in margins) == 1
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['free-orientation BEM field projection','depth-weighted inverse volume initialization','shared amplifier and conductivity estimation','multiscale 3D spatial attention refinement'],wrong_controls_failed=4,strong_baseline_failed_regimes=count,strong_baseline_multi_axis_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
