from pathlib import Path
import re
import ast
import json

a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
grade = (task/'tests/grade.py').read_text()
bounds = [ast.literal_eval(re.search(r'^'+key+r' = np.array\((.*)\)',grade,re.M)[1])
          for key in ('LIMIT','CAP')]
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs = ['oracle2','oracle3','unseen1','unseen2']
metrics = ['Early W1','Late MMD²','Transition velocity','Excess','Missing']
names = ['Moderate dispersion','Large plate effects','Cell contamination','Aliquot displacement',
         'Abrupt commitment','Maturity imbalance','Weakly excited PC axis','Assay noise',
         'Broad transition and high scatter','Sharp switch with plate drift','Compression and aliquot faults',
         'Skew with mixed contamination']
def readlog(run):
    txt = (a/(run+'.log')).read_text()
    vec = lambda s:list(map(float,s.split()))
    r = [vec(s) for s in re.findall(r'^row \d+ (.+)$', txt,re.M)]
    assert len(r)==12 and 'Traceback' not in txt
    p = vec(re.search(r'^pooled (.+)$',txt,re.M)[1])
    worst = list(map(max,zip(*r)))
    fail = [[k for k in range(5) if row[k]>bounds[1][k]] for row in r]
    reward = re.search(r'^reward (.+)',txt,re.M)[1]
    assert reward == ('1.0' if run in runs else '0.0')
    assert (all(x<=b for x,b in zip(p,bounds[0])) and not any(fail)) == (reward=='1.0')
    tm = re.search(r'^real\s+(\d+)m([.\d]+)s',txt,re.M)
    return dict(raw=r,pool=p,worst=worst,fail=fail,reward=reward,
                secs=60*float(tm[1])+float(tm[2]),peak=int(re.search(r'^peak (\d+)',txt,re.M)[1]))
data = {run:readlog(run) for run in runs+controls}
dev = data['oracle2']
held = data['unseen1']
assert dev['raw']==data['oracle3']['raw'] and held['raw']==data['unseen2']['raw']
strong = data[controls[-1]]
killed = sum(len(axes)>=2 for axes in strong['fail'])
assert killed>=4
longest=max(data[k]['secs'] for k in runs)
peak=max(data[k]['peak'] for k in runs)
assert longest<=120 and peak<=3*1024**3
out = []
def add(line=''):
    out.append(line)
add("""# Round 0 validation

## Engineering scope

The task is a controlled inverse problem for destructive single-cell measurements. Each panel contains 30,720 individual five-dimensional observations in 192 microcultures. Independent aliquots of each entry distribution evolve under a local maturity-dependent generator. Four changing PC coordinates couple to all five PCs, including a conserved direction. Entry distributions correlate with maturity. A shared commitment transition and slower drift vary between panels. No cell identifiers survive between visits. Additive plate effects, displaced whole aliquots and within-sample contamination confound the trajectories. The 12 settings vary these effects, excitation and maturity coverage. This is synthetic PC-space validation. There is no claim of biological causal discovery or performance on clinical data.

The model file supplies the working upstream decoder and the editable encoder. The worker receives only the five observation arrays for one panel at a time and sends back generators. The scorer verifies the frozen source digest and runs the original batched matrix exponential and derivative operator on both submissions and truth. Its signed expression-space lift uses the original projection and source multiplication. The original Laplace MMD² kernel scores late distributions. An independent SciPy calculation of all five scores agreed within 6.94e-17 absolute on a perturbed panel (crosscheck.log). This test also checked exact recovery and rejection of invalid inputs. No external weights, network or hardware accelerator are required.

The private solution uses adaptive robust centroids and a profiled common transition fit. It jointly refines latent initial populations, plate offsets, background coefficients and the location and width of commitment using robust reweighting and exponential tangent updates. The single inferred generator must account for every metric. Weak estimates can suppress excess at the cost of missing contributions. Smoothing can improve bulk estimates while flattening transition velocities. Exponential propagation makes late distributions sensitive to small biases.

## Verification

All trials use the authorized ARM64 base and the task dev tag with network disabled, a 3 GiB cgroup, two CPUs, all four thread settings at 2, automatic removal and no GPU. The image needs no installs. Harbor 0.28.0 parsed task.toml. The test harness runs in the main container. The public smoke is a single shape and invariant check. The dev and holdout suites use independent seed roots 481592 and 769402173 respectively, each with 12 × 32 panels. The holdout changes only that root after calibration. No hidden targets or synthesis parameters are provided to the encoder. Both pairs of runs reproduced all 60 regime metrics exactly as printed in full precision.

| Run | Reward | Verifier wall s | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|""")
for run in runs+controls:
    v=data[run]
    add(f"| {run} | {v['reward']} | {v['secs']:.3f} | {v['peak']/2**20:.2f} | {600/v['secs']:.2f}× |")
add(f"""
Slowest oracle verification took {longest:.3f} s with {600/longest:.2f}× timeout headroom. Maximum oracle container peak was {peak/2**20:.2f} MiB. Wall times include Python startup. The verifier has no host speed scoring term.

## Acceptance margins

Headroom is 100 × (limit − error) / limit. For a common per-regime ceiling the binding error is the largest of the 12 means. Each regime must also pass separately. Printed values are rounded for display only.

| Lock | Axis | Limit | Dev error | Margin | Holdout error | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for key,limit in zip(['pool','worst'],bounds):
    for i,name in enumerate(metrics):
        x,y,b=dev[key][i],held[key][i],limit[i]
        m,h=[100*(1-z/b) for z in [x,y]]
        assert 15<=m<=24 and 15<=h<=24
        add(f'| {key} | {name} | {b} | {x:.9g} | {m:.2f}% | {y:.9g} | {h:.2f}% |')
add("""
Both suites passed every discrete gate on both runs. Each run checked 384 float64 arrays of shape (16,5,5), including 6,144 finite generators, exact zero first rows and per-generator Frobenius norm ≤ 2. All 60 regime comparisons and five pooled comparisons passed. There is no partial credit.

## Negative controls

The untouched starter emits zero operators. The bypass provides the full alternative solver as a separately importable module, runs the smoke against it, and leaves the integrated path untouched. The static estimator fits a global generator with plate fixed effects and six robust reweighting steps. The competent baseline uses robust cell locations, cubic B-spline regularization across maturity, all visits in integral matching, iterative plate calibration, reweighted multi-time latent state smoothing with matrix exponentials, and ten trajectory residual corrections. Each control completed the entire verifier. Exact pooled errors are in metric order.

| Control | Early | Late | Velocity | Excess | Missing | Failed pooled axes | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for k in controls:
    d=data[k]
    add('| '+k+' | '+' | '.join(map(str,d['pool']))+' | '+str(sum(x>y for x,y in zip(d['pool'],bounds[0])))+' | '+str(sum(len(x)>=2 for x in d['fail']))+' | '+d['reward']+' |')
add("""
For both oracle columns, utilization is the maximum of the five regime errors divided by their respective ceilings. Any value above one fails. The final column gives every axis whose ceiling the strong baseline exceeded.

| Regime | Dev utilization | Holdout utilization | Strong baseline failures |
|---|---:|---:|---|""")
for i,title in enumerate(names):
    util=[max(z/b for z,b in zip(d['raw'][i],bounds[1])) for d in [dev,held]]
    add(f'| {i} {title} | {util[0]:.5f} | {util[1]:.5f} | '+', '.join(metrics[j] for j in strong['fail'][i])+' |')
add("""
Full precision regime traces are in the named run logs. To reproduce, build the specified dev tag from the task environment, then run check.sh with oracle2 oracle3 unseen1 unseen2 nop standalone_bypass decoupled_or_static strong_competent_baseline. The private unseen directory contains the seed-only variant. The tests establish discrimination against these controls. No actual blind frontier-agent solve was measured here.""")
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
s=json.loads((a/'seed_spec.json').read_text())
state=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,
           repo_url=s['repo_url'],commit_sha=s['head_sha'],
           real_system_mechanisms=['Destructive single-cell snapshot inference with plate effects',
           'Maturity-conditioned local generator and matrix exponential decoding',
           'Held-out population transport and kernel discrepancy',
           'Transition velocity and signed expression-space attribution'],
           wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
(a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
