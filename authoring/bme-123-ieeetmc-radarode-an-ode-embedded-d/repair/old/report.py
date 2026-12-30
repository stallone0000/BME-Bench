import ast, json, re
from pathlib import Path
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/seed['task_id']
def read(name):
    return (a/(name+'.log')).read_text()
def data(name):
    return json.loads(next(s for s in read(name).splitlines() if s.startswith('{')))
def get(name,key):
    return float(re.search('^'+key+r' ([0-9.]+)',read(name),re.M).group(1))
def lowkey(name):
    return re.search('^'+name+r' = np.array\((.*)\)', (t/'tests/grade.py').read_text(),re.M).group(1)
pooled, worst=map(lambda x:ast.literal_eval(lowkey(x)),('POOL','WORST'))
names=list(ast.literal_eval(next(stmt.value for stmt in ast.parse((t/'tests/phantom.py').read_text()).body if isinstance(stmt,ast.Assign))))
assert len(names)==12
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
oracles=['oracle1','oracle2','oracle3','oracle4']
assert all(get(x,'reward')==0 for x in controls)
o=data('oracle1')
assert all(get(x,'reward')==1 and data(x)==o for x in oracles)
assert all(get(x,'cgroup_peak_bytes')<3*2**30 for x in controls+oracles)
assert all('NotImplementedError' in read(x) for x in controls[:2])
assert 'bitwise_equal True' in read('equivalence')
axes=['R','RR','T','W','Z']
def fails(v,cap):
    return [x for x,y,z in zip(axes,v,cap) if y>z]
s=data(controls[-1])
nfail=sum(len(fails(v,worst))>=2 for v in s['regimes'])
assert nfail>=4 and len(fails(s['pooled'],pooled))>=2
def nums(v):
    return ' | '.join(f'{x:.7f}' for x in v)
def failed(v):
    return ', '.join(fails(v,worst)) or 'none'
def row(label,x,cap):
    h=(cap-x)/max(cap,x) if x<=cap else (x-cap)/x
    assert .15<=h<=.24
    return f'| {label} | {x:.8f} | {cap:g} | {100*h:.2f}% | {100*abs(cap-x)/min(x,cap):.2f}% |'
body=[]
for i,label in enumerate(['R (ms)','RR (ms)','T (ms)','W (mV)','Z (mV)']):
    body.append(row('Pooled '+label,o['pooled'][i],pooled[i]))
    body.append(row('Worst regime '+label,max(r[i] for r in o['regimes']),worst[i]))
rmax,rrmin,low,high=o['extremes']
body.extend([row('Max absolute R error (ms)',rmax,22),row('Min separation (ms), lower limit',rrmin,450),
             row('Max absolute relative peak error',max(1-low,high-1),.195)])
peak=max(get(x,'cgroup_peak_bytes') for x in oracles)
runtime=max(get(x,'total_verifier_s') for x in oracles[-2:])
assert runtime<120 and runtime*4<600
img=re.search('writing image (sha256:\\w+)'.replace('\\\\','\\'),read('build')).group(1)
report=f"""# Round 0 author report

## Fit and benchmark boundary

The seed passes the source and offline feasibility gate. See PROVENANCE.md for the full-text and source crosswalk. The released network defaults to a temporal ablation and lacks trained weights. We use its executable cardiac dynamics and two inference extension points. The apparatus is a calibrated research phantom. Its mechanical-to-electrical transfer calibration, sensor perturbations and tolerances are benchmark choices. No patient inference, original cohort scores or clinical safety claims follow from this experiment.

The CPU path meets the limits comfortably on ARM64. The GPU flag in the seed was overridden under the CPU allowance. There is no compose override, GPU reservation, added package, network dependency or training loop. The image keeps root for Harbor. The verifier uses a separate low-privilege Python worker with Linux Landlock read restrictions for submitted code. This was tested in Docker on the target kernel. No Harbor agent trial was run.

## Coupling and execution evidence

The 36 recordings cover 1,152 beats. Each trial uses a deterministic independent seed, 50 channels at 200 Hz and its own two signed, spatially varying short carrier packets. The receiver has low-rank moving interference, unequal gains, intermittent channel faults and a delayed path. The clean packet strengths share a variable gain. Orientation changes their gain ratio and phase. Duration changes closure timing. Contraction and duration also change mechanical lag, so a correct packet count alone cannot determine the R anchors. Consecutive intervals control time scaling of the individual voltage cycles. Suppressing timing jitter may suppress real interval variation, and waveform alignment cannot compensate for incorrect morphology in the cycle score.

The submission enters CNNLSTMDecoder.forward and ECGParameterEstimator.forward. The verifier authenticates immutable prefixes and modules and builds a separate trusted renderer without either submitted suffix. It constructs 2,304 200-sample trajectories for truth and prediction together using scale_output, ode1_solver and all three upstream derivatives. W, Z, T and the amplitude gate use those trajectories. A separate script or replaced renderer cannot supply a voltage trace to grading. The control logs confirm the untouched entry point fails. Private equivalence.py compared the release function bodies from a read-only mount with the clean workspace on 81 seeded parameter vectors. All 16,200 float32 samples were bitwise equal, maximum absolute difference 0.

The reference estimates common motion and local receiver variance, computes time-dependent packet inner products and chooses a counted temporal path with paired support. It profiles the orientation trajectory across both events, cancels secondary returns, refines fractional timing, and regularizes inferred contraction and duration before electrical registration. The temporal and morphology modules both participate. The public smoke is only a four-row interface check.

## Calibration

Headroom uses distance from the limit divided by the larger of achieved and allowed values. The final column uses the smaller denominator to make the convention auditable. All limits are upper limits except minimum separation. Each worst regime row uses the maximum of the 12 regime means. The voltage ratio extrema were {low:.8f} and {high:.8f}.

| Axis | Oracle | Limit | Headroom | Other denominator |
|---|---:|---:|---:|---:|
{chr(10).join(body)}

The discrete gates have no percentage tolerance. Both heads ran for 36/36 records. All 1,152 rows were finite float64 triples in range, with 1,116 valid inter-beat separations. Zero corruption events, 5/5 pooled and 60/60 regime checks passed. Every scored beat is retained. The hard bounds are tighter than the paper's corruption rules for this instrument.

## Controls and discrimination

| Submission | Interface | Pooled axes failed | Regimes failing ≥2 axes | Beat checks | Reward |
|---|---|---:|---:|---|---:|
| nop | unimplemented temporal head | — | — | — | 0.0 |
| standalone_bypass | unimplemented temporal head | — | — | — | 0.0 |
"""
for c in controls[2:]+oracles[:1]:
    v=data(c)
    report+=f"| {c} | pass | {len(fails(v['pooled'],pooled))} | {sum(len(fails(row,worst))>=2 for row in v['regimes'])} | {'pass' if v['safe'] else 'fail'} | {get(c,'reward'):.1f} |\n"
report+="""
The standalone module provides an independent multichannel template detector and voltage synthesizer and leaves the entry classes untouched. The static control uses quiet covariance, first-packet matching, refractory spacing and fixed lag and morphology. The strong control uses a shrunk covariance, subspace residual clipping, a 41-angle normalized response bank, paired-event scoring, dynamic programming with a count and interval cost, joint orientation likelihood smoothing, parabolic time refinement, fractional amplitude correction and regularized actuator inversion. It passed smoke and returned all records. Its errors independently exceed the pooled and regime limits even without the beat checks. The controls measure algorithmic baselines. A frontier model run remains untested.

| Pooled | R ms | RR ms | T ms | W mV | Z mV |
|---|---:|---:|---:|---:|---:|
"""
for c in controls[2:]+oracles[:1]:
    report+=f"| {c} | {nums(data(c)['pooled'])} |\n"
report+="""
### Regime means

| Regime | Implementation | R ms | RR ms | T ms | W mV | Z mV | Failed axes |
|---|---|---:|---:|---:|---:|---:|---|
"""
for name,ref,b in zip(names,o['regimes'],s['regimes']):
    report+=f'| {name} | reference | {nums(ref)} | {failed(ref)} |\n| {name} | strong | {nums(b)} | {failed(b)} |\n'
report+=f"""
## Reproduction

Image `bmebench-a-{seed['task_id']}:dev` built from the task environment. Image ID `{img}`. Private run.sh takes a control name or oracle run label. Each invocation starts a fresh disposable container with two CPUs, no network, 3 GiB RAM and no extra swap. Read-only mounts provide exactly one solution and the verifier. The verifier writes the Harbor reward file. Logs in this folder preserve raw measurements and outcomes.

| Run | Scoring time s | Full test.sh s | Cgroup peak bytes | Reward |
|---|---:|---:|---:|---:|
"""
for c in oracles:
    elapsed=f"{get(c,'total_verifier_s'):.3f}" if c in oracles[-2:] else '—'
    report+=f"| {c} | {get(c,'elapsed_s'):.3f} | {elapsed} | {int(get(c,'cgroup_peak_bytes'))} | 1.0 |\n"
report+=f"""
All four fresh runs produced identical unrounded metric arrays, extrema and decisions. The final two consecutive runs timed the entire verifier from shell entry. The slower total was {runtime:.3f} s, giving {600/runtime:.1f}× headroom against 600 s. The largest observed reference cgroup peak was {peak/2**30:.3f} GiB including cache. VRAM use was zero. See PUBLIC-HANDOFF.md for the verified public manifest.
"""
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['50-channel two-vibration mechanical displacement sensing','time-varying orientation and electromechanical delay estimation','upstream PQRST trajectory integration','interval-dependent continuous ECG reconstruction'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
